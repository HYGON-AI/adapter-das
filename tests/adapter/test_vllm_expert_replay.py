# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Run installed Core expert classes outside the plugin-free host interpreter."""

import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch


def test_core_expert_replay():
    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip("requires HCU")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] not in ("gfx936", "gfx938"):
        pytest.skip("synthetic expert Graph replay requires gfx936 or gfx938")
    if importlib.metadata.version("vllm").split("+")[0] != "0.36.0":
        pytest.skip("the expert ABI is pinned to vLLM 0.36.0")
    env = dict(
        os.environ,
        HCU_ADAPTER_HOST="vllm",
        VLLM_PLUGINS="hcu_adapter",
        HCU_DEEPGEMM_BRIDGE="1",
        VLLM_HCU_USE_CUSTOM_OPS="1",
    )
    env.pop("PYTHONOPTIMIZE", None)
    # Plugin discovery and the Core capability caches must see these flags
    # before the first import. No installed process state is reused.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys; runpy.run_path(sys.argv[1])['_check_experts']()",
            str(Path(__file__).resolve()),
        ],
        check=True,
        timeout=260,
        env=env,
    )


def _check_experts():
    import vllm
    from hcu_adapter.bridges import vllm_deep_gemm as bridge

    assert vllm.__version__.split("+")[0] == "0.36.0"

    assert bridge.install()
    from vllm.platforms import current_platform
    from vllm.utils.deep_gemm import DeepGemmQuantScaleFMT
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation as Act
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig as Q
    from vllm.model_executor.layers.fused_moe.modular_kernel import ExpertTokensMetadata
    from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
        DeepGemmExperts,
        _valid_deep_gemm,
    )
    from vllm.model_executor.layers.fused_moe.experts.batched_deep_gemm_moe import (
        BatchedDeepGemmExperts,
    )

    # Core 0.36 checks NVIDIA JIT tooling in is_deep_gemm_supported().
    # Exercise both real grouped experts through the DTK provider on ROCm.
    assert current_platform.is_rocm() and bridge.support_deep_gemm()
    assert DeepGemmQuantScaleFMT.from_oracle() == DeepGemmQuantScaleFMT.FLOAT32
    torch.set_num_threads(1)
    E, H, I = 3, 2048, 768
    F = torch.float8_e4m3fn

    def run_case(dtype, act, batch):
        m = 40 if batch else 128
        alpha, beta = (1.0, 0.0) if act == Act.SILU else (1.702, 1.0)
        config = SimpleNamespace(
            in_dtype=dtype,
            swiglu_limit=None,
            swiglu_alpha=None,
            swiglu_beta=None,
            activation_situ_beta=None,
            activation_situ_linear_beta=None,
        )

        def ones(*dims, dt=torch.float32):
            return torch.ones(*dims, dtype=dt, device="cuda")

        ws1 = ones(E, 2 * I // 128, H // 128) / H
        ws2 = (
            torch.arange(1, E + 1, device="cuda")[:, None, None]
            * ones(E, H // 128, I // 128)
        ) / I
        quant = Q.make(
            F,
            block_shape=[128, 128],
            w1_scale=ws1,
            w2_scale=ws2,
            gemm1_alpha=alpha,
            gemm1_beta=beta,
        )
        op = (
            BatchedDeepGemmExperts(config, quant, m, 1)
            if batch
            else DeepGemmExperts(config, quant)
        )
        w1, w2 = ones(E, 2 * I, H, dt=F), ones(E, H, I, dt=F)
        shape = (E, m) if batch else (m,)
        x = ones(*shape, H, dt=F)
        xs = ones(*shape, H // 128)
        if not batch:
            assert not _valid_deep_gemm(x[:127], w1, w2) and _valid_deep_gemm(x, w1, w2)
        out = ones(*shape, H, dt=dtype)
        ids = torch.zeros(m, 1, device="cuda", dtype=torch.int64)
        weights = ones(m, 1)
        counts = torch.zeros(E, dtype=torch.int32, device="cuda")
        meta = ExpertTokensMetadata(counts, None)
        ws = op.workspace_shapes(m, 2 * I, H, 1, E, E, meta, act)
        w13 = ones(*ws[0], dt=dtype)
        scratch = ones(*ws[1], dt=dtype)

        def run():
            op.apply(
                out,
                x,
                w1,
                w2,
                weights,
                ids,
                act,
                E,
                None,
                xs,
                None,
                w13,
                scratch,
                meta,
                False,
            )

        def prepare(i):
            c = (
                [[1, 0, 40], [40, 33, 0], [0, 0, 40], [32, 40, 1]]
                if batch
                else [[63, 0, 65], [0, 64, 64], [128, 0, 0], [1, 126, 1]]
            )[i]
            counts.copy_(torch.tensor(c, dtype=torch.int32, device="cuda"))
            if not batch:
                ids.copy_(torch.arange(E).repeat_interleave(torch.tensor(c)).view(m, 1))
            xs.fill_([1.0, 0.5, 1.25, 0.75][i])
            out.fill_(-99)

        def check():
            gate = xs[..., 0]
            val = gate * torch.sigmoid(gate * alpha) * (gate + beta)
            if batch:
                live = torch.arange(m, device="cuda")[None, :] < counts[:, None]
                expert = torch.arange(1, E + 1, device="cuda")[:, None]
                assert (out[~live] == -99).all()
            else:
                live = torch.ones(m, dtype=torch.bool, device="cuda")
                expert = ids[:, 0] + 1
            ref = (val * expert).unsqueeze(-1).expand_as(out)[live]
            actual = out.float()[live]
            torch.testing.assert_close(actual, ref, rtol=0.015, atol=0.0)

        prepare(0)
        for _ in range(3):
            run()
        check()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run()
        for i in (1, 2, 3):
            prepare(i)
            g.replay()
            check()

    for dtype in (torch.float16, torch.bfloat16):
        for act, batch in [
            (Act.SILU, False),
            (Act.SWIGLUOAI_UNINTERLEAVE, False),
            (Act.SILU, True),
        ]:
            print(f"Core FP8 experts: {dtype=} {act=} {batch=}", flush=True)
            run_case(dtype, act, batch)
