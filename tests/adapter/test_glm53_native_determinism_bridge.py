# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""CPU contracts for late native deterministic inference activation."""

import importlib
import os
import sys
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch

from hcu_adapter import hcu_config, hcu_env
from hcu_adapter.bridges import sglang_glm53_determinism as bridge
from hcu_adapter.features.glm53_determinism import batch_invariant_mean as mean

BLOCK = {"quant_method": "fp8", "weight_block_size": [128, 128]}
GLM = NS(architectures=["Other", "Glm5NextForConditionalGeneration"], quantization_config=BLOCK)
NEXT = NS(architectures=["Glm5NextForConditionalGenerationNextN"], quantization_config=BLOCK)
OTHER = NS(architectures=["DeepseekV3ForCausalLM"], quantization_config=BLOCK)
FIXED = hcu_config.BACKEND_CATALOG["glm53_block_fp8_determinism"]["vars"]["fixed"]


@pytest.mark.parametrize("kind", ["glm5_next_text", "glm5_next", "glm5v_next"])
def test_target(kind):
    assert bridge.is_glm53_flash_block_fp8(GLM)
    assert bridge.is_glm53_flash_block_fp8(
        {"model_type": kind, "text_config": NS(quantization_config=NS(**BLOCK))}
    )
    assert bridge.is_glm53_flash_block_fp8(
        NS(model_type=kind, text_config={"quantization_config": BLOCK})
    )


@pytest.mark.parametrize(
    "config",
    [
        OTHER,
        None,
        {"model_type": "glm5_next", "dtype": "bfloat16"},
        NS(model_type="glm5_next", quantization_config={"quant_method": "compressed-tensors"}),
        NS(model_type="glm5_next", quantization_config={**BLOCK, "quant_method": "w4a8"}),
        NS(model_type="glm5_next", quantization_config={"quant_method": "fp8"}),
        NS(model_type="glm5_next", quantization_config={**BLOCK, "weight_block_size": []}),
    ],
)
def test_exclusions(config):
    assert not bridge.is_glm53_flash_block_fp8(config)


@pytest.fixture
def host(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(bridge, "_registered", False)
    monkeypatch.setattr(hcu_config, "_STATE", {"loaded": True, "overrides": {}})
    monkeypatch.setattr(sys, "meta_path", sys.meta_path.copy())
    monkeypatch.delitem(sys.modules, bridge._RUNNER, raising=False)
    hooks = []

    def register(name):
        assert name == "handle_deterministic_inference"
        return hooks.append

    def view(args):
        return NS(**{**vars(args), **getattr(args, "declarations", {})})

    model = Mock(return_value=NS(hf_config=GLM))
    choices, radix = ["triton", "fa3"], ["triton"]
    ops = NS(bmm_batch_invariant=Mock(), is_batch_invariant_mode_enabled=Mock(return_value=False))

    def enable(enable_bmm=True):
        ops.is_batch_invariant_mode_enabled.return_value = True
        if enable_bmm:
            monkeypatch.setattr(torch, "bmm", ops.bmm_batch_invariant)

    ops.enable_batch_invariant_mode = Mock(side_effect=enable)
    platform = NS(is_hip=False)
    envs = NS(SGLANG_DETERMINISTIC_NCCL_NCHANNELS=NS(get=lambda: 4))
    modules = {
        "sglang": NS(),
        "sglang.srt": NS(),
        "sglang.srt.model_executor": NS(__path__=[str(tmp_path)], __spec__=None),
        "sglang.srt.arg_groups": NS(
            attention_hook=NS(
                resolving_view=view,
                model_config_of=model,
                ConnectorType=NS(INSTANCE="instance"),
                parse_connector_type=lambda path: path,
            )
        ),
        "sglang.srt.arg_groups.resolution_hooks": NS(register_resolution_hook=register),
        "sglang.srt.arg_groups.overrides": NS(resolved_view=view),
        "sglang.srt.server_args": NS(
            DETERMINISTIC_ATTENTION_BACKEND_CHOICES=choices,
            RADIX_SUPPORTED_DETERMINISTIC_ATTENTION_BACKEND=radix,
        ),
        "sglang.srt.batch_invariant_ops": NS(batch_invariant_ops=ops),
        "sglang.srt.runtime_context": NS(get_platform=lambda: platform),
        "sglang.srt.environ": NS(envs=envs),
    }
    (tmp_path / "model_runner.py").write_text(
        "class ModelRunner:\n"
        "    def init_torch_distributed(self): return self.distribute()\n"
        "    def initialize(self): return self.load_model()\n"
        "    def maybe_enable_batch_invariant_mode(self): return self.original()\n"
    )
    calls = []
    features = "hcu_adapter.features.glm53_determinism"
    for parent, name, entry in [
        ("hcu_adapter.bridges", "sglang_allreduce", "install_ordered_tp_reduce"),
        ("hcu_adapter", "sglang_tilelang_mhc", "install"),
        ("hcu_adapter", "dsa_topk", "install_ordered_short_kpool"),
        *(
            (features, name, "install")
            for name in (
                "kda_invariant_projection",
                "mhc_invariant_stats",
                "glm53_invariant_eagle",
                "glm53_invariant_mla",
                "lightop_block_fp8_moe",
            )
        ),
    ]:
        installer = NS(**{entry: lambda key=name: calls.append(key)})
        monkeypatch.setattr(importlib.import_module(parent), name, installer, raising=False)

    args = NS(
        enable_deterministic_inference=True,
        rl_on_policy_target=None,
        attention_backend="dsa",
        model_path="local",
        tp_size=8,
        disable_radix_cache=False,
    )
    with (
        patch.dict(sys.modules, modules),
        patch.dict(os.environ, {"HCU_ADAPTER_HOST": "none"}, clear=True),
    ):
        yield NS(
            args=args,
            model=model,
            hooks=hooks,
            choices=choices,
            radix=radix,
            calls=calls,
            batch=ops.enable_batch_invariant_mode,
            platform=platform,
            envs=envs,
        )


def arm(host):
    bridge.install_native_bridge()
    bridge.install_native_bridge()
    assert bridge._RUNNER not in sys.modules
    assert len(host.hooks) == 1
    return host.hooks[0]


@pytest.mark.parametrize("rl,backend", [(False, "dsa"), (True, "dsa"), (False, "triton")])
def test_resolution(host, rl, backend):
    args = host.args
    args.enable_deterministic_inference = not rl
    args.rl_on_policy_target = "fsdp" if rl else None
    args.attention_backend = backend
    os.environ.update(HCU_FUSED_MOE_IMPL="aiter", HCU_GLM53_FIXED_DSA_MATMUL="0")

    def previous(record):
        assert record is args and record.attention_backend == backend
        assert ("dsa" in host.choices) == ("dsa" in host.radix) == (backend == "dsa")
        assert not host.calls
        if rl:
            record.declarations = {"enable_deterministic_inference": True}
        return 17

    assert arm(host)(args, previous) == 17
    assert host.choices == ["triton", "fa3"] and host.radix == ["triton"]
    assert not args.disable_radix_cache
    assert os.environ["HCU_FUSED_MOE_IMPL"] == "aiter"
    assert os.environ["HCU_GLM53_FIXED_DSA_MATMUL"] == "0"
    assert not host.calls
    assert os.environ["HCU_GLM53_FIXED_EAGLE_PROJECTIONS"] == "1"
    assert os.environ["SGLANG_OPT_USE_TILELANG_MHC_PRE"] == "false"
    assert os.environ["SGLANG_OPT_USE_TILELANG_MHC_POST"] == "false"


@pytest.mark.parametrize("hf,backend", [(OTHER, "dsa"), (GLM, "invalid"), (GLM, "dsa")])
def test_failure_restores_only_own_entries(host, hf, backend):
    host.model.return_value.hf_config = hf
    host.args.attention_backend = backend
    host.radix.append("dsa")

    def previous(args):
        assert ("dsa" in host.choices) == (hf is GLM and backend == "dsa")
        if args.attention_backend not in host.choices:
            raise ValueError("unsupported")
        raise ValueError("later validation")

    with pytest.raises(
        ValueError, match="later validation" if hf is GLM and backend == "dsa" else "unsupported"
    ):
        arm(host)(host.args, previous)
    assert host.choices == ["triton", "fa3"] and host.radix == ["triton", "dsa"]
    assert not host.calls and not FIXED.keys() & os.environ.keys()


@pytest.mark.parametrize("enabled,path", [(False, "local"), (True, "instance")])
def test_skip_model_lookup(host, enabled, path):
    host.args.enable_deterministic_inference = enabled
    host.args.model_path = path
    previous = Mock()
    arm(host)(host.args, previous)
    previous.assert_called_once_with(host.args)
    host.model.assert_not_called()
    assert not host.calls


def test_lookup_failure_delegates(host):
    host.model.side_effect = ValueError("missing config")
    previous = Mock(return_value=17)
    assert arm(host)(host.args, previous) == 17
    previous.assert_called_once_with(host.args)
    assert not FIXED.keys() & os.environ.keys()


def test_missing_runner(host, tmp_path):
    (tmp_path / "model_runner.py").unlink()
    arm(host)
    finder = next(
        f
        for f in sys.meta_path
        if isinstance(f, bridge._ModulePatchFinder) and f.target == bridge._RUNNER
    )
    assert finder.find_spec(bridge._RUNNER) is None
    assert finder not in sys.meta_path
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(bridge._RUNNER)


@pytest.mark.parametrize("explicit", [False, True])
def test_yaml_defaults(host, tmp_path, explicit):
    config = tmp_path / "adapter.yaml"
    config.write_text("version: 1\nops:\n  fused_moe: aiter\n")
    os.environ["HCU_CONFIG"] = str(config)
    key = "HCU_FUSED_MOE_IMPL"
    if explicit:
        os.environ[key] = "triton"
    hcu_config.load(force=True)
    arm(host)(host.args, Mock())
    assert (key in os.environ) == explicit
    expected = ("triton", "explicit") if explicit else ("aiter", "config")
    assert hcu_env.resolve(key) == expected


@pytest.mark.parametrize(
    "configured,explicit,expected",
    [(None, None, "1"), ("false", None, "false"), ("0", None, "0"), ("0", "true", "true")],
)
def test_fixed_yaml_exports_sglang_settings(host, tmp_path, configured, explicit, expected):
    key = "SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK"
    config = tmp_path / "adapter.yaml"
    settings = (
        "version: 1\nops:\n  glm53_block_fp8_determinism: fixed\n"
        "hosts:\n  sglang:\n    env:\n"
        '      SGLANG_OPT_USE_TILELANG_MHC_PRE: "true"\n'
        '      SGLANG_OPT_USE_TILELANG_MHC_POST: "0"\n'
    )
    if configured is not None:
        settings += f'      {key}: "{configured}"\n'
    config.write_text(settings)
    os.environ["HCU_CONFIG"] = str(config)
    if explicit is not None:
        os.environ[key] = explicit
    hcu_config.load(force=True)
    arm(host)(host.args, Mock())
    assert os.environ[key] == expected
    assert os.environ["SGLANG_OPT_USE_TILELANG_MHC_PRE"] == "true"
    assert os.environ["SGLANG_OPT_USE_TILELANG_MHC_POST"] == "0"
    for name in FIXED:
        if name.startswith("HCU_"):
            assert name not in os.environ
            assert hcu_env.resolve(name) == ("1", "config")


def test_optional_lightop_requires_explicit_opt_in(host):
    os.environ["HCU_GLM53_LIGHTOP_BLOCK_FP8_MOE"] = "1"
    arm(host)(host.args, Mock())
    assert not host.calls
    bridge.activate_glm53_deterministic_worker(NS(server_args=host.args))
    assert os.environ["HCU_FUSED_MOE_IMPL"] == "triton"
    assert "lightop_block_fp8_moe" in host.calls


def test_non_hip(host, monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    bridge.install_native_bridge()
    assert not host.hooks
    assert not hasattr(
        importlib.import_module(bridge._RUNNER).ModelRunner.initialize, "__wrapped__"
    )


@pytest.mark.parametrize("rl", [False, True])
def test_worker_before_load(host, rl):
    arm(host)
    module = importlib.import_module(bridge._RUNNER)
    runner = module.ModelRunner()
    runner.server_args = host.args
    if rl:
        host.args.enable_deterministic_inference = False
        host.args.declarations = {"enable_deterministic_inference": True}
    runner.model_config = NS(hf_config=GLM)

    def load():
        assert FIXED.items() <= os.environ.items()
        assert os.environ["HCU_FUSED_MOE_IMPL"] == "triton"
        assert sorted(host.calls) == sorted(
            [
                "sglang_allreduce",
                "sglang_tilelang_mhc",
                "dsa_topk",
                "kda_invariant_projection",
                "mhc_invariant_stats",
                "glm53_invariant_eagle",
                "glm53_invariant_mla",
            ]
        )
        return "loaded"

    runner.load_model = load
    assert runner.initialize() == "loaded"


@pytest.mark.parametrize("hip,channels", [(False, "4"), (False, "2"), (True, None)])
def test_ray_before_distributed(host, hip, channels):
    arm(host)
    runner = importlib.import_module(bridge._RUNNER).ModelRunner()
    runner.server_args = host.args
    runner.model_config = NS(hf_config=NEXT)
    host.platform.is_hip = hip
    if channels == "2":
        del host.envs.SGLANG_DETERMINISTIC_NCCL_NCHANNELS
    os.environ.update(
        SGLANG_OPT_USE_TILELANG_MHC_PRE="true", SGLANG_OPT_USE_TILELANG_MHC_POST="true"
    )
    runner.load_model = Mock()

    def distribute():
        runner.load_model.assert_not_called()
        assert FIXED.items() <= os.environ.items()
        assert os.environ["SGLANG_ENABLE_DETERMINISTIC_INFERENCE"] == "1"
        assert os.environ["SGLANG_FLASHINFER_MOE_FUSED_FINALIZE"] == "0"
        assert os.environ["SGLANG_OPT_USE_TILELANG_MHC_PRE"] == "true"
        assert os.environ["SGLANG_OPT_USE_TILELANG_MHC_POST"] == "true"
        assert os.environ.get("NCCL_ALGO") == (None if hip else "allreduce:tree")
        assert os.environ.get("NCCL_MIN_NCHANNELS") == channels
        assert os.environ.get("NCCL_MAX_NCHANNELS") == channels
        assert "sglang_tilelang_mhc" in host.calls
        assert "mhc_invariant_stats" in host.calls
        return 17

    runner.distribute = distribute
    assert runner.init_torch_distributed() == 17
    os.environ.update(NCCL_ALGO="Ring", SGLANG_FLASHINFER_MOE_FUSED_FINALIZE="1")
    runner.initialize()
    runner.load_model.assert_called_once_with()
    assert os.environ["NCCL_ALGO"] == "Ring"
    assert os.environ["SGLANG_FLASHINFER_MOE_FUSED_FINALIZE"] == "1"


@pytest.mark.parametrize("path,failed", [("local", False), ("instance", False), ("local", True)])
def test_bf16_draft(host, path, failed):
    arm(host)
    runner = importlib.import_module(bridge._RUNNER).ModelRunner()
    runner.server_args = host.args
    host.args.model_path = path
    runner.is_draft_worker = True
    runner.model_config = NS(hf_config=NS(dtype="bfloat16"))
    runner.original = Mock()
    if failed:
        host.model.side_effect = ValueError
    os.environ["HCU_GLM53_FIXED_DSA_MATMUL"] = "1"
    runner.maybe_enable_batch_invariant_mode()
    if path == "instance":
        host.model.assert_not_called()
    if failed or path == "instance":
        runner.original.assert_called_once_with()
    else:
        host.batch.assert_called_once_with(enable_bmm=False)


@pytest.mark.parametrize("pre_enabled", [True, False])
def test_bmm_interception(host, pre_enabled):
    arm(host)
    runner = importlib.import_module(bridge._RUNNER).ModelRunner()
    runner.server_args = host.args
    runner.model_config = NS(hf_config=GLM)
    os.environ["HCU_GLM53_FIXED_DSA_MATMUL"] = "1"
    if pre_enabled:
        host.batch(enable_bmm=True)
        with pytest.raises(RuntimeError, match="bmm_batch_invariant"):
            runner.maybe_enable_batch_invariant_mode()
        return

    runner.maybe_enable_batch_invariant_mode()
    host.batch.assert_called_once_with(enable_bmm=False)
    hits = []

    class Capture(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            hits.append(func)
            return func(*args, **(kwargs or {}))

    x = torch.ones(1, 2, 2)
    with Capture():
        result = torch.bmm(x, x)
    assert hits == [torch.bmm]
    torch.testing.assert_close(result, 2 * x)


@pytest.mark.parametrize(
    "hf,enabled,flag,skip",
    [
        (GLM, True, "1", True),
        (OTHER, True, "1", False),
        (GLM, True, "0", False),
        (GLM, False, "1", False),
    ],
)
def test_batch_mode(host, hf, enabled, flag, skip):
    module = importlib.import_module(bridge._RUNNER)
    bridge.install_native_bridge()
    runner = module.ModelRunner()
    runner.server_args = host.args
    host.args.enable_deterministic_inference = enabled
    runner.model_config = NS(hf_config=hf)
    runner.original = Mock()
    if not enabled or hf is OTHER:
        runner.load_model = Mock()
        runner.initialize()
        runner.load_model.assert_called_once_with()
        assert not host.calls
    os.environ["HCU_GLM53_FIXED_DSA_MATMUL"] = flag
    runner.maybe_enable_batch_invariant_mode()
    if skip:
        host.batch.assert_called_once_with(enable_bmm=False)
        runner.original.assert_not_called()
    else:
        runner.original.assert_called_once_with()
        host.batch.assert_not_called()


@pytest.fixture
def kernels(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "test")
    triton = ModuleType("triton")
    triton.language = NS(constexpr=int)
    triton.Config = Mock()
    triton.cdiv = lambda a, b: -(a // -b)
    triton.jit = lambda fn=None, **kw: fn or (lambda f: f)
    triton.heuristics = triton.autotune = lambda *a, **kw: lambda f: f
    with (
        patch.dict(sys.modules, {"triton": triton, "triton.language": triton.language}),
        patch.dict(os.environ),
    ):
        yield


def test_late_gate_hits_fixed_launch_and_anchor(kernels):
    name = "hcu_adapter.fla_hcu.kda"
    key = "HCU_KDA_FIXED_SAFE_GATE_ANCHOR"
    os.environ[key] = "0"
    for dep in ("cumsum", "chunk_delta_h", "chunk_intra", "l2norm", "index", "op", "utils"):
        sys.modules["hcu_adapter.fla_hcu." + dep] = MagicMock()
    spec = importlib.util.find_spec(name)
    kda = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kda)
    fixed, tuned = MagicMock(), MagicMock()
    kda._kda_gate_chunk_cumsum_vector_jit = fixed
    kda.kda_gate_chunk_cumsum_vector_kernel = tuned
    g = torch.empty(1, 16, 2, 128)
    offsets = torch.tensor([0, 16])
    kda.prepare_chunk_indices = lambda *args: torch.tensor([[0, 0]])
    kda.kda_gate_chunk_cumsum(g, g, 64, cu_seqlens=offsets, lower_bound=-5.0)
    tuned.__getitem__.assert_called_once()
    fixed.__getitem__.assert_not_called()

    os.environ[key] = "1"
    kda.chunk_kda_fwd_intra = Mock(side_effect=StopIteration)
    with pytest.raises(StopIteration):
        kda.chunk_kda_fwd(g, g, g, g, g, 1.0, None, None, offsets, A_log=g, lower_bound=-5.0)
    fixed.__getitem__.assert_called_once_with((8, 1, 2))
    assert fixed.__getitem__.return_value.call_args.kwargs["num_warps"] == 8
    assert kda.chunk_kda_fwd_intra.call_args.kwargs["fixed_gate_anchor"] is True
    tuned.__getitem__.assert_called_once()

    os.environ[key] = "0"
    with pytest.raises(StopIteration):
        kda.chunk_kda_fwd(g, g, g, g, g, 1.0, None, None, offsets, A_log=g, lower_bound=-5.0)
    assert kda.chunk_kda_fwd_intra.call_args.kwargs["fixed_gate_anchor"] is False
    assert tuned.__getitem__.call_count == 2
    fixed.__getitem__.assert_called_once()


def test_late_dense_hits_real_gemm_and_caches(kernels, monkeypatch):
    import hcu_adapter
    from hcu_adapter import deep_gemm_dtk

    monkeypatch.delattr(hcu_adapter, "dense_block_fp8", raising=False)

    key = "HCU_FIXED_BLOCK_FP8_DENSE"
    os.environ.update(HCU_TRITON_MASKED="0", HCU_TRITON_CONTIG="0", HCU_TRITON_MASKED_FP8="0")
    os.environ[key] = "0"
    sys.modules.pop("deep_gemm", None)
    sys.modules["deepgemm"] = NS(
        fp8_gemm=Mock(),
        fp8_paged_mqa_logits=Mock(),
        get_paged_mqa_logits_metadata=Mock(),
        get_num_sms=Mock(),
        fp8_mqa_logits=Mock(),
    )
    sys.modules.pop("hcu_adapter.dense_block_fp8", None)
    kernel = MagicMock()
    sys.modules["sglang.kernels.ops.gemm.fp8_kernel"] = NS(_w8a8_block_fp8_matmul=kernel)
    fallback = Mock(return_value="fallback")
    monkeypatch.setattr(deep_gemm_dtk, "fp8_gemm_nt_dequant", fallback)
    with patch("importlib.util.find_spec", return_value=None):
        shim = deep_gemm_dtk.install()
    assert "hcu_adapter.dense_block_fp8" not in sys.modules

    class HipTensor(torch.Tensor):
        is_cuda = True

    a = torch.empty(2, 128, dtype=torch.float8_e4m3fn).as_subclass(HipTensor)
    b = torch.empty(128, 128, dtype=a.dtype)
    out = torch.empty(2, 128, dtype=torch.bfloat16)
    args = ((a, torch.ones(2, 1)), (b, torch.ones(1, 1)), out)
    assert shim.fp8_gemm_nt(*args) == "fallback"
    os.environ[key] = "1"
    assert shim.fp8_gemm_nt(*args) is out
    kernel.__getitem__.assert_called_once_with((2,))
    assert kernel.__getitem__.return_value.call_args.kwargs["BLOCK_SIZE_K"] == 128
    module = sys.modules["hcu_adapter.dense_block_fp8"]
    monkeypatch.setattr(module, "gemm_nt", Mock(side_effect=AssertionError))
    assert shim.fp8_gemm_nt(*args) is out
    assert kernel.__getitem__.call_count == 2
    fallback.assert_called_once()
    os.environ[key] = "0"
    assert shim.fp8_gemm_nt(*args) == "fallback"


@pytest.mark.parametrize(
    ("total", "expected"),
    [
        (-1, (0, 0, 0)),
        (0, (0, 0, 0)),
        (123, (123, 1, 1)),
        (2**20, (2**20, 1, 1)),
        (4095 * 4096, (2**20, 16, 1)),
        (4096 * 4096, (2**20, 16, 1)),
        (4097 * 4096, (2**20, 17, 1)),
        (4352 * 4096, (2**20, 17, 1)),
        (2**20 * 65535, (2**20, 65535, 1)),
        (2**20 * 65535 + 1, (2**20, 65535, 2)),
    ],
)
def test_mean_grid(total, expected):
    grid = mean.compute_mean_grid(total)
    assert grid == expected
    assert grid[0] * 256 < 2**32
    assert grid[1] <= 65535
    assert grid[0] * grid[1] * grid[2] >= total


@pytest.fixture
def mean_kernel(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    kernel = MagicMock()
    monkeypatch.setattr(mean, "_mean_kernel_hip", kernel, raising=False)
    return kernel


@pytest.mark.parametrize(
    ("shape", "dim", "keepdim", "dtype", "mnk", "expected", "grid"),
    [
        ((4096, 4, 4096), -2, False, torch.bfloat16, (4096, 4, 4096), (4096, 4096), (2**20, 16, 1)),
        ((2, 3, 4, 5), 2, True, torch.int32, (6, 4, 5), (2, 3, 1, 5), (30, 1, 1)),
        ((2, 3, 4), -1, False, torch.float32, (6, 4, 1), (2, 3), (6, 1, 1)),
    ],
)
def test_mean_launch(mean_kernel, shape, dim, keepdim, dtype, mnk, expected, grid):
    x = torch.empty(shape, dtype=dtype, device="meta")
    out = mean.mean_dim_hip(x, dim, keepdim)
    assert out.shape == expected
    assert out.dtype == (torch.float32 if dtype == torch.int32 else dtype)
    mean_kernel.__getitem__.assert_called_once_with(grid)
    launch = mean_kernel.__getitem__.return_value
    launch.assert_called_once()
    src, dst, *args = launch.call_args.args
    assert src.shape == mnk and dst.shape == (mnk[0], mnk[2])
    assert src.dtype == dst.dtype == out.dtype
    assert args == [*src.stride(), *dst.stride(), *mnk]
    assert launch.call_args.kwargs == {
        "BLOCK_SIZE": 1024,
        "GRID_X": 2**20,
        "GRID_Y": 65535,
        "num_warps": 4,
    }


def test_mean_noncontiguous(mean_kernel):
    x = torch.arange(24).reshape(2, 4, 3).transpose(1, 2)
    out = mean.mean_dim_hip(x, -2, keepdim=True, dtype=torch.float64)
    mean_kernel.__getitem__.assert_called_once_with((8, 1, 1))
    src, dst, *args = mean_kernel.__getitem__.return_value.call_args.args
    assert src.stride() == x.stride() == (12, 1, 3)
    assert args == [12, 1, 3, 4, 1, 2, 3, 4]
    assert src.dtype == out.dtype == torch.float64
    assert dst.data_ptr() == out.data_ptr()
    assert out.shape == (2, 1, 4)


@pytest.mark.parametrize("shape", [(0, 4, 8), (8, 4, 0)])
def test_mean_empty_output(mean_kernel, shape):
    out = mean.mean_dim_hip(torch.empty(shape, dtype=torch.int32), 1)
    assert out.shape == (shape[0], shape[2])
    assert out.dtype == torch.float32
    mean_kernel.__getitem__.assert_not_called()


@pytest.mark.parametrize("preloaded", [True, False])
def test_mean_import_order(host, tmp_path, preloaded, mean_kernel):
    sys.modules["sglang.srt"].__spec__ = None
    sys.modules["sglang.srt"].__path__ = [str(tmp_path)]
    sys.modules.pop(bridge._BATCH_PACKAGE)
    sys.modules.pop(bridge._BATCH_MODULE, None)
    package_dir = tmp_path / "batch_invariant_ops"
    package_dir.mkdir()
    (package_dir / "__init__.py").write_text("from .batch_invariant_ops import mean_dim\n")
    (package_dir / "batch_invariant_ops.py").write_text(
        "def mean_dim(*args): raise AssertionError\n"
        "def mean_batch_invariant(x, dim): return mean_dim(x, dim[0])\n"
    )
    if preloaded:
        importlib.import_module(bridge._BATCH_PACKAGE)
    with (
        patch.dict(mean.registry._RECORDS),
        patch.dict(mean.registry._BOUND),
        patch.object(mean.registry, "register", wraps=mean.registry.register) as register,
    ):
        arm(host)
        if not preloaded:
            assert bridge._BATCH_PACKAGE not in sys.modules
        from sglang.srt.batch_invariant_ops import batch_invariant_ops, mean_dim

        package = sys.modules[bridge._BATCH_PACKAGE]
        assert mean_dim is package.mean_dim is batch_invariant_ops.mean_dim is mean.mean_dim_hip
        assert mean.registry.get("batch_invariant_mean")["impl"] == "mean_dim_hip"
        with torch.library._scoped_library("aten", "IMPL", "AutogradCPU") as lib:
            lib.impl("mean.dim", batch_invariant_ops.mean_batch_invariant)
            assert torch.empty(3, 2).mean(dim=0).shape == (2,)
        mean_kernel.__getitem__.assert_called_once_with((2, 1, 1))
        mean.patch_module(batch_invariant_ops)
        mean.patch_package(package)
        register.assert_called_once_with(
            "batch_invariant_mean",
            mean.mean_dim_hip,
            target=f"{bridge._BATCH_MODULE}:mean_dim",
            mechanism=mean.registry.MECH_REBIND,
        )
    assert mean_dim is package.mean_dim is batch_invariant_ops.mean_dim is mean.mean_dim_hip
    assert mean_dim._hcu_hip_3d_grid
    assert not any(
        isinstance(f, bridge._ModulePatchFinder) and f.target != bridge._RUNNER
        for f in sys.meta_path
    )
