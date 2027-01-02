# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Real public unquantized expert provider, raw weights and changed-input Graph.

Keep this in the fresh-interpreter vLLM host lane, outside common/SGLang tests.
"""

from dataclasses import replace

import pytest
import torch


@pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(), reason="requires HCU"
)
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16))
@pytest.mark.parametrize("activation_name", ("SILU", "GELU"))
@pytest.mark.parametrize("geometry", ((8, 256, 128, 2), (256, 2048, 512, 8)))
@torch.inference_mode()
def test_raw_experts_eager_and_changed_input_graph(
    monkeypatch, dtype, activation_name, geometry
):
    _check_experts(monkeypatch, dtype, activation_name, geometry)


@pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(), reason="requires HCU"
)
@pytest.mark.parametrize("size,geometry", (
    (2, (256, 2048, 512, 8)),
    (4, (256, 2048, 512, 8)),
    (4, (64, 1024, 384, 4)),
    (8, (256, 3072, 1024, 8)),
    (8, (128, 4096, 1536, 8)),
    (8, (512, 2560, 640, 10)),
))
@torch.inference_mode()
def test_bw1000_ep_changed_input_graph(monkeypatch, size, geometry):
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx936":
        pytest.skip("requires BW1000")
    for rank in range(size):
        _check_experts(monkeypatch, torch.bfloat16, "SILU", geometry, size, rank)


@pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(), reason="requires HCU"
)
@pytest.mark.parametrize("ep_size", (1, 2))
@torch.inference_mode()
def test_post_silu_clamp_graph(monkeypatch, ep_size):
    _check_experts(monkeypatch, torch.bfloat16, "SWIGLUSTEP", (64, 1024, 384, 4), ep_size)


def _check_experts(monkeypatch, dtype, activation_name, geometry, ep_size=1, ep_rank=0):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FUSED_MOE_UNQUANTIZED_CONFIG,
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )

    from hcu_adapter.bridges.vllm_moe_aiter import get_compatibility
    from hcu_adapter.bridges.vllm import SUPPORTED_HCU_ARCHES

    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch not in SUPPORTED_HCU_ARCHES:
        pytest.skip("requires a supported HCU platform")
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "0")
    experts, hidden, intermediate, topk = geometry
    activation = getattr(MoEActivation, activation_name)
    parallel = FusedMoEParallelConfig.make_no_parallel()
    local_experts, mapping, mask = experts, None, None
    if ep_size > 1:
        from vllm.model_executor.layers.fused_moe.expert_map_manager import (
            determine_expert_map,
        )
        from hcu_adapter.bridges.vllm_moe_aiter import install_ipc_method

        install_ipc_method()
        parallel = replace(parallel, use_ep=True, ep_size=ep_size, ep_rank=ep_rank,
                           all2all_backend="allgather_reducescatter")
        local_experts, mapping, mask = determine_expert_map(
            ep_size, ep_rank, experts, return_expert_mask=True,
        )
        mask = mask.cuda()
    config = FusedMoEConfig(
        num_experts=experts, experts_per_token=topk, hidden_dim=hidden,
        intermediate_size=intermediate, num_local_experts=local_experts,
        num_logical_experts=experts, activation=activation, device="cuda",
        routing_method=RoutingMethodType.Default,
        moe_parallel_config=parallel,
        in_dtype=dtype, moe_backend="aiter",
    )
    provider = get_compatibility()
    assert provider.architecture == arch
    if ep_size == 4 and not provider.raw_experts:
        # The legacy platform provider has no gfx936 EP4 mask contract.
        assert not provider.supports_pre_processed_weights_for_config(config)
        assert not provider.supports_config(config)[0]
        return
    assert provider.supports_config(config) == (True, None)
    provider.prepare()
    torch.manual_seed(931)
    rows = 3
    x = torch.randn(rows, hidden, device="cuda", dtype=dtype)
    w1 = torch.randn(local_experts, 2 * intermediate, hidden, device="cuda", dtype=dtype)
    w1.mul_(hidden ** -.5)
    if activation_name == "SWIGLUSTEP":
        # Exercise both bounds with ordinary random input. Unit-variance
        # projections almost never reach 7 and would hide a plain SiLU path.
        w1.mul_(8.)
    w2 = torch.randn(local_experts, hidden, intermediate, device="cuda", dtype=dtype)
    w2.mul_(intermediate ** -.5)
    if activation_name == "SWIGLUSTEP":
        w2.div_(64.)
    original_w1, original_w2 = w1.clone(), w2.clone()
    ids = torch.empty(rows, topk, device="cuda", dtype=torch.int32)
    weights = torch.empty(rows, topk, device="cuda", dtype=torch.float32)
    backing = torch.full((rows + 2, hidden), 99., device="cuda", dtype=dtype)
    out = backing[1:-1]

    def produce(wave):
        x.copy_(torch.randn_like(x))
        if mapping is None:
            ids.copy_((torch.arange(rows * topk, device="cuda").reshape(rows, topk)
                       * (wave + 1) + wave) % experts)
            weights.copy_(torch.randn_like(weights).softmax(-1))
        else:
            logits = torch.randn(rows, experts, device="cuda")
            if wave == 1:  # No local hits: replay must clear the previous output.
                logits[:, mask[:-1].bool()] = -torch.inf
            else:
                # Keep at least one local route even for small EP8 batches.
                logits[:, ep_rank * local_experts + wave] = 5.0
            scores, indices = logits.softmax(-1).topk(topk)
            ids.copy_(indices)
            weights.copy_(scores / scores.sum(-1, keepdim=True))
        # Independent CPU FP32 reference for the selected raw experts, including
        # dtype storage between the two GEMMs. No vendor sorting/layout reuse.
        cpu_x, cpu_ids, cpu_weights = x.cpu().float(), ids.cpu(), weights.cpu()
        reference = torch.zeros(rows, hidden)
        for row in range(rows):
            for slot in range(topk):
                expert = int(cpu_ids[row, slot])
                if mapping is not None:
                    expert = int(mapping[expert])
                    if expert < 0:
                        continue
                gate, up = (w1[expert].cpu().float() @ cpu_x[row]).chunk(2)
                gate = (torch.nn.functional.gelu(gate) if activation_name == "GELU"
                        else torch.nn.functional.silu(gate))
                if activation_name == "SWIGLUSTEP":
                    gate, up = gate.clamp(max=7.), up.clamp(-7., 7.)
                intermediate_value = (gate * up).to(dtype).float()
                down = (w2[expert].cpu().float() @ intermediate_value).to(dtype).float()
                reference[row].add_(down * cpu_weights[row, slot])
        return reference

    def run():
        provider.apply(config, FUSED_MOE_UNQUANTIZED_CONFIG, out, x, w1, w2,
            weights, ids, activation, experts, mask, None, None, None, None,
            None, False)

    def check(reference, *, empty=False):
        actual = out.cpu().float()
        assert bool((backing[[0, -1]] == 99).all())
        if empty:
            assert not reference.count_nonzero() and not actual.count_nonzero()
            return
        error = (actual - reference).norm() / reference.norm().clamp_min(1e-12)
        cosine = torch.nn.functional.cosine_similarity(
            actual.flatten(), reference.flatten(), dim=0)
        assert error < .02, float(error)
        assert cosine > .999, float(cosine)
        torch.testing.assert_close(actual, reference, atol=.03, rtol=.03)

    expected = produce(0)
    converted_w1, converted_w2 = provider.convert_weights(config, w1, w2)
    assert converted_w1 is w1 and converted_w2 is w2
    for _ in range(3):
        run()
    torch.cuda.synchronize()
    check(expected)
    addresses = [t.data_ptr() for t in (x, w1, w2, ids, weights, out)]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for wave in (1, 2):
        expected = produce(wave)
        graph.replay()
        torch.cuda.synchronize()
        observed = out.clone()
        check(expected, empty=ep_size > 1 and wave == 1)
        run()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, observed, atol=0, rtol=0)
        assert addresses == [t.data_ptr() for t in (x, w1, w2, ids, weights, out)]
    torch.testing.assert_close(w1, original_w1, atol=0, rtol=0)
    torch.testing.assert_close(w2, original_w2, atol=0, rtol=0)


@pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(), reason="requires HCU"
)
@pytest.mark.parametrize("size,geometry", (
    (2, (128, 2048, 768, 8)), (2, (256, 2048, 512, 8)),
    (4, (512, 4096, 1024, 10)), (8, (512, 4096, 1024, 10)),
))
@torch.inference_mode()
def test_gfx938_ep_changed_input_graph(monkeypatch, size, geometry):
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx938":
        pytest.skip("requires gfx938")
    if size > 2:
        from hcu_adapter.bridges.vllm_moe_aiter import get_compatibility

        if not get_compatibility().raw_experts:
            pytest.skip("requires the raw EP provider")
    for rank in range(size):
        _check_experts(monkeypatch, torch.bfloat16, "SILU", geometry, size, rank)
