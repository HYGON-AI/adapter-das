"""Real vLLM config/CPU tensor contracts for the HCU AITER MoE ABI.

Run in an isolated vLLM environment, HCU_ADAPTER_HOST=vllm,
VLLM_PLUGINS=none and GPUs hidden, in its own interpreter:
python -m pytest -q tests/adapter/test_vllm_moe_aiter.py
"""

from dataclasses import replace

import pytest
import torch
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)

from hcu_adapter.bridges.vllm_moe_aiter import HcuUnquantizedAiterCompatibility
from hcu_adapter.bridges import vllm_moe_aiter as bridge
from hcu_adapter.bridges.vllm_capabilities import AITER_MOE_ARCHES


@pytest.fixture(autouse=True)
def padding_disabled(monkeypatch):
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "0")
    # These CPU cases exercise real Core config and Adapter admission. Vendor
    # queries require a device; their boundary and native execution have their
    # own suites. Do not disguise another architecture as the live GPU.
    monkeypatch.setattr(
        bridge, "_raw_layout_support", lambda *args: (True, None), raising=False
    )


def config(**kwargs):
    values = dict(
        num_experts=8,
        experts_per_token=2,
        hidden_dim=256,
        intermediate_size=128,
        num_local_experts=8,
        num_logical_experts=8,
        activation=MoEActivation.SILU,
        device="cuda",
        routing_method=RoutingMethodType.Default,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16,
        moe_backend="aiter",
    )
    values.update(kwargs)
    return FusedMoEConfig(**values)


@pytest.mark.parametrize("architecture", sorted(AITER_MOE_ARCHES))
def test_exact_hardware_and_requested_policy(architecture):
    for arch in ("", "gfx942", "gfx928", architecture + ":unknown"):
        assert not HcuUnquantizedAiterCompatibility(arch).supports_config(config())[0]
    provider = HcuUnquantizedAiterCompatibility(architecture)
    assert provider.supports_config(config()) == (True, None)
    assert provider.supports_config(config(in_dtype=torch.float16)) == (True, None)
    assert not provider.supports_config(config(moe_backend="auto"))[0]


@pytest.mark.parametrize(
    "change",
    [
        {"has_bias": True},
        {"is_lora_enabled": True},
        {"in_dtype": torch.float32},
        {"activation": MoEActivation.SWIGLUOAI},
        {"hidden_dim_unpadded": 255},
        {"intermediate_size_per_partition_unpadded": 127},
        {"intermediate_size": 129},
        {"swiglu_limit": 7.0},
        {"swiglu_alpha": 2.0},
        {"swiglu_beta": 1.0},
        {"activation_situ_beta": 1.0},
        {"intermediate_pad": 1},
        {"apply_router_weight_on_input": True},
    ],
)
@pytest.mark.parametrize("architecture", sorted(AITER_MOE_ARCHES))
def test_unsupported_semantics_refused_before_weights(change, architecture):
    # 0.36 stores this option on the layer. Keep testing admission of
    # callers which expose the legacy attribute on their config object.
    if "apply_router_weight_on_input" in change:
        moe = config()
        moe.apply_router_weight_on_input = True
    else:
        moe = config(**change)
    supported, reason = HcuUnquantizedAiterCompatibility(architecture).supports_config(moe)
    assert not supported
    assert isinstance(reason, str) and reason


@pytest.mark.parametrize("architecture", sorted(AITER_MOE_ARCHES))
def test_ep_rejected_with_real_parallel_config(architecture):
    parallel = replace(
        FusedMoEParallelConfig.make_no_parallel(), use_ep=True, ep_size=2, dp_size=2
    )
    assert not HcuUnquantizedAiterCompatibility(architecture).supports_config(
        config(moe_parallel_config=parallel)
    )[0]


@pytest.mark.parametrize("architecture", sorted(AITER_MOE_ARCHES))
def test_raw_layout_contract_is_lossless_and_repeatable(architecture):
    provider = HcuUnquantizedAiterCompatibility(architecture)
    w1 = torch.arange(8 * 256 * 256).reshape(8, 256, 256).to(torch.bfloat16)
    w2 = torch.arange(8 * 256 * 128).reshape(8, 256, 128).to(torch.bfloat16)
    snapshots = [w.clone() for w in (w1, w2)]
    for _ in range(2):
        a, b = provider.convert_weights(config(), w1, w2)
        assert a is w1 and b is w2
        assert torch.equal(a, snapshots[0]) and torch.equal(b, snapshots[1])
        assert not getattr(a, "is_shuffled", False)
        assert not getattr(b, "is_shuffled", False)
    w1.is_shuffled = True
    with pytest.raises(ValueError, match="layout"):
        provider.convert_weights(config(), w1, w2)


@pytest.mark.parametrize("ep_size", [1, 2, 8])
def test_post_silu_clamp_reaches_raw_router(monkeypatch, ep4_method, ep_size):
    parallel = replace(
        FusedMoEParallelConfig.make_no_parallel(), use_ep=ep_size > 1, ep_size=ep_size,
        ep_rank=0, all2all_backend="allgather_reducescatter",
    )
    moe = config(
        num_experts=64, num_logical_experts=64, num_local_experts=64 // ep_size,
        activation=MoEActivation.SWIGLUSTEP, moe_parallel_config=parallel,
    )
    seen = []

    def layout(*args):
        seen.append(args[7])
        return True, None

    monkeypatch.setattr(bridge, "_raw_layout_support", layout)
    provider = HcuUnquantizedAiterCompatibility("gfx936")
    for limit in (None, 7.0):
        assert provider.supports_config(replace(moe, swiglu_limit=limit)) == (True, None)
    for limit in (0.0, 10.0, float("nan")):
        assert not provider.supports_config(replace(moe, swiglu_limit=limit))[0]
    assert not HcuUnquantizedAiterCompatibility("gfx936", raw_experts=False).supports_config(moe)[0]
    assert seen == ["swiglustep", "swiglustep"]


def test_no_publication_on_import_or_config_query():
    provider = HcuUnquantizedAiterCompatibility("gfx936")
    provider.supports_config(config())
    with pytest.raises(AttributeError):
        torch.ops.hcu_adapter.vllm_aiter_unquantized_moe.default


@pytest.mark.parametrize("architecture", sorted(AITER_MOE_ARCHES))
def test_padding_default_materialized_before_cache(monkeypatch, architecture):
    from vllm import envs

    from hcu_adapter.infra import hcu_env
    from hcu_adapter.bridges.vllm_moe_aiter import configure_padding_policy

    # Only the external hardware probe is substituted; real env/config readers.
    monkeypatch.setattr(hcu_env, "arch_name", lambda: architecture)
    monkeypatch.delenv("VLLM_MOE_SKIP_PADDING", raising=False)
    assert envs.VLLM_MOE_SKIP_PADDING
    configure_padding_policy("aiter")
    assert not envs.VLLM_MOE_SKIP_PADDING


@pytest.mark.parametrize("architecture", sorted(AITER_MOE_ARCHES))
def test_vendor_refusal_precedes_conversion(monkeypatch, architecture):
    monkeypatch.setattr(bridge, "_raw_layout_support", lambda *args: (False, "no raw route"))
    provider = HcuUnquantizedAiterCompatibility(architecture)
    assert provider.supports_config(config()) == (False, "no raw route")
    with pytest.raises(ValueError, match="no raw route"):
        provider.convert_weights(config(), None, None)


@pytest.mark.parametrize("backend", ("aiter", "auto"))
@pytest.mark.parametrize("experts", [None, 128, 256])
def test_core_keeps_explicit_refusal_and_auto_fallback(monkeypatch, backend, experts):
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.fused_moe.oracle import unquantized as oracle

    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
    if experts is None:
        reason = "no raw route"
        monkeypatch.setattr(bridge, "_raw_layout_support", lambda *args: (False, reason))
        moe = config(moe_backend=backend)
    else:
        reason = "expert_mask"
        monkeypatch.setattr(rocm_aiter_ops, "is_fused_moe_enabled", lambda: False)
        monkeypatch.setattr(bridge, "_IPC_METHOD", None)
        moe = replace(ep4_config(experts), moe_backend=backend)
    provider = HcuUnquantizedAiterCompatibility("gfx938")

    class VendorExperts:
        @staticmethod
        def is_supported_config(cls, moe_config, *args):
            return provider.supports_config(moe_config)

    class RemainingExperts:
        @staticmethod
        def is_supported_config(cls, moe_config, *args):
            return True, None

    choices = oracle.UnquantizedMoeBackend
    monkeypatch.setattr(oracle, "_get_priority_backends", lambda _: [choices.AITER, choices.TRITON])
    monkeypatch.setattr(oracle, "backend_to_kernel_cls", lambda choice: [
        VendorExperts if choice == choices.AITER else RemainingExperts
    ])
    monkeypatch.setattr(oracle.rocm_aiter_ops, "is_rdna_aiter_enabled", lambda: False)
    if backend == "aiter":
        with pytest.raises(ValueError, match=reason):
            oracle.select_unquantized_moe_backend(moe)
    else:
        assert oracle.select_unquantized_moe_backend(moe) == (
            choices.TRITON, RemainingExperts
        )


@pytest.mark.parametrize("architecture", sorted(AITER_MOE_ARCHES))
@pytest.mark.parametrize("backend,enabled,normalize", (
    ("aiter", False, True), ("auto", True, True),
    ("auto", False, False), ("triton", True, False),
))
def test_padding_policy_does_not_import_vendor(
    monkeypatch, architecture, backend, enabled, normalize
):
    from hcu_adapter.infra import hcu_env

    def unexpected_import(name):
        raise AssertionError("startup must not import vendor")

    monkeypatch.setattr(bridge, "import_module", unexpected_import)
    monkeypatch.setattr(hcu_env, "arch_name", lambda: architecture)
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1" if enabled else "0")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "1" if enabled else "0")
    monkeypatch.delenv("VLLM_MOE_SKIP_PADDING", raising=False)
    bridge.configure_padding_policy(backend)
    from vllm import envs

    assert envs.VLLM_MOE_SKIP_PADDING is not normalize


@pytest.mark.parametrize("architecture", ("", "gfx942", "gfx928", "gfx938:unknown"))
def test_padding_policy_preserves_non_hcu_platform(monkeypatch, architecture):
    from hcu_adapter.infra import hcu_env
    from vllm import envs

    monkeypatch.setattr(hcu_env, "arch_name", lambda: architecture)
    monkeypatch.delenv("VLLM_MOE_SKIP_PADDING", raising=False)
    bridge.configure_padding_policy("aiter")
    assert envs.VLLM_MOE_SKIP_PADDING


@pytest.mark.parametrize(
    "size,experts,hidden,width,topk",
    [
        (2, 128, 2048, 768, 8),
        (2, 256, 2048, 512, 8),
        (4, 256, 2048, 512, 8),
        (4, 64, 1024, 384, 4),
        (8, 256, 3072, 1536, 8),
        (8, 256, 3072, 1024, 8),
        (8, 128, 4096, 1536, 8),
        (8, 512, 2560, 640, 10),
        (8, 512, 4096, 1024, 10),
    ],
)
@pytest.mark.parametrize("arch", ["gfx936", "gfx938"])
def test_bf16_ep_contract(arch, monkeypatch, ep4_method, size, experts, hidden, width, topk):
    parallel = replace(
        FusedMoEParallelConfig.make_no_parallel(), use_ep=True, ep_size=size,
        ep_rank=size - 1, all2all_backend="allgather_reducescatter",
    )
    moe = config(
        num_experts=experts, num_logical_experts=experts, num_local_experts=experts // size,
        hidden_dim=hidden, intermediate_size=width, experts_per_token=topk,
        moe_parallel_config=parallel,
    )
    provider = HcuUnquantizedAiterCompatibility(arch)
    calls = []
    def record_layout(*args):
        calls.append(args)
        return True, None

    monkeypatch.setattr(bridge, "_raw_layout_support", record_layout)
    assert provider.supports_config(moe) == (True, None)
    assert calls[0][3:7] == (experts // size, hidden, width, topk)
    assert calls[0][-1] == experts + 1
    for change in (dict(in_dtype=torch.float16), dict(moe_backend="auto"),
                   dict(activation=MoEActivation.GELU), dict(experts_per_token=experts + 1),
                   dict(num_local_experts=1)):
        assert not provider.supports_config(replace(moe, **change))[0]
    for change in (dict(ep_rank=size), dict(ep_rank=-1), dict(enable_eplb=True),
                   dict(dp_size=2), dict(tp_size=2), dict(sp_size=2), dict(pcp_size=2),
                   dict(all2all_backend="passthrough")):
        other = replace(parallel, **change)
        assert not provider.requires_expert_mask(experts, hidden, width, topk, other)
    assert not provider.requires_expert_mask(experts - 1, hidden, width, topk, parallel)
    assert not provider.requires_expert_mask(experts, hidden, width, 0, parallel)
    assert len(calls) == 1

    # An aligned, different width must reach the vendor, even when the
    # installed router refuses it. A static geometry table cannot decide.
    rejected = (False, "no raw vendor layout")

    def reject_layout(*args):
        calls.append(args)
        return rejected

    monkeypatch.setattr(bridge, "_raw_layout_support", reject_layout)
    other = config(
        num_experts=experts, num_logical_experts=experts, num_local_experts=experts // size,
        hidden_dim=hidden, intermediate_size=width + 128, experts_per_token=topk,
        moe_parallel_config=parallel,
    )
    assert provider.supports_config(other) == rejected
    assert calls[-1][3:7] == (experts // size, hidden, width + 128, topk)


def ep4_config(experts):
    hidden, intermediate = {128: (4096, 1536), 256: (3072, 1024)}[experts]
    parallel = replace(
        FusedMoEParallelConfig.make_no_parallel(), use_ep=True, ep_size=4,
        tp_size=1, dp_size=1, pcp_size=1, sp_size=1,
    )
    return config(
        num_experts=experts, num_logical_experts=experts,
        num_local_experts=experts // parallel.ep_size,
        hidden_dim=hidden, intermediate_size=intermediate, experts_per_token=8,
        moe_parallel_config=parallel,
    )


@pytest.mark.parametrize("release,raw", [("0.33.0", False), ("0.36.0+hcu", True)])
@pytest.mark.parametrize("arch", ["gfx936", "gfx938"])
def test_ep_partition_is_scoped_to_raw_provider(monkeypatch, release, raw, arch):
    from hcu_adapter.bridges import vllm
    from hcu_adapter.infra import hcu_env

    monkeypatch.setattr(vllm, "_installed_vllm_version", lambda: release)
    monkeypatch.setattr(hcu_env, "arch_name", lambda: arch)
    provider = bridge._compatibility_for_process.__wrapped__(0)
    for size in (2, 4, 8):
        p = replace(FusedMoEParallelConfig.make_no_parallel(), use_ep=True, ep_size=size,
                    ep_rank=size - 1, all2all_backend="allgather_reducescatter")
        assert provider.requires_expert_mask(256, 2048, 512, 8, p) == (raw or size == 2)
        assert provider.requires_expert_mask(64, 1024, 384, 4, p) == raw
        assert not provider.requires_expert_mask(65, 1024, 384, 4, p)


@pytest.fixture
def ep4_method(monkeypatch):
    from hcu_adapter.infra import registry
    from vllm.model_executor import custom_op

    monkeypatch.setattr(custom_op, "op_registry_oot", custom_op.op_registry_oot.copy())
    monkeypatch.setattr(bridge, "_IPC_METHOD", None)
    monkeypatch.setattr(registry, "register", lambda **kwargs: None)
    bridge.install_ipc_method()
    bridge.install_ipc_method()
    return bridge._IPC_METHOD


@pytest.mark.parametrize("experts", [128, 256])
def test_ep4_geometry_and_ipc_admission(monkeypatch, ep4_method, experts):
    from vllm._aiter_ops import rocm_aiter_ops

    monkeypatch.setattr(rocm_aiter_ops, "is_fused_moe_enabled", lambda: False)
    moe = ep4_config(experts)
    hidden, intermediate = moe.hidden_dim, moe.intermediate_size_per_partition
    parallel = moe.moe_parallel_config
    provider = HcuUnquantizedAiterCompatibility("gfx938")
    assert provider.supports_pre_processed_weights_for_config(moe)
    assert provider.supports_config(moe) == (True, None)
    assert provider.requires_expert_mask(experts, hidden, intermediate, 8, parallel)
    legacy = HcuUnquantizedAiterCompatibility("gfx938", raw_experts=False)
    assert legacy.requires_expert_mask(experts, hidden, intermediate, 8, parallel)
    assert not legacy.requires_expert_mask(experts, hidden, intermediate, 7, parallel)
    assert not legacy.requires_expert_mask(experts, hidden, intermediate // 2, 8, parallel)
    assert not provider.supports_pre_processed_weights_for_config(
        replace(moe, num_local_experts=moe.num_local_experts - 1)
    )
    # gfx936 requires the explicit allgather/reducescatter policy.
    other = HcuUnquantizedAiterCompatibility("gfx936")
    assert other.supports_config(moe)[0] == (parallel.all2all_backend == "allgather_reducescatter")
    assert not provider.supports_pre_processed_weights_for_config(config())


@pytest.mark.parametrize("experts", [128, 256])
def test_ep4_core_mask_without_plugin(monkeypatch, experts):
    from vllm._aiter_ops import rocm_aiter_ops

    monkeypatch.setattr(rocm_aiter_ops, "is_fused_moe_enabled", lambda: True)
    monkeypatch.setattr(bridge, "_IPC_METHOD", None)
    provider = HcuUnquantizedAiterCompatibility("gfx938")
    assert provider.supports_config(ep4_config(experts)) == (True, None)


@pytest.mark.parametrize("enabled", [True, False])
def test_non_ep_oot_preserves_custom_op_switch_and_stats(monkeypatch, ep4_method, enabled):
    from types import SimpleNamespace
    from vllm.model_executor import custom_op
    from vllm.model_executor.layers.fused_moe import unquantized_fused_moe_method as core

    original = core.UnquantizedFusedMoEMethod
    name = "unquantized_fused_moe"
    settings = SimpleNamespace(
        custom_ops=["none", "+" + name] if enabled else ["all", "-" + name],
        enabled_custom_ops=set(), disabled_custom_ops=set(),
    )
    monkeypatch.setattr(custom_op, "get_cached_compilation_config", lambda: settings)
    monkeypatch.setattr(
        core, "select_unquantized_moe_backend",
        lambda **kwargs: (core.UnquantizedMoeBackend.TRITON, object),
    )
    method = original(config(moe_backend="triton"))
    assert type(method) is ep4_method
    assert method.enabled() is enabled
    assert method.name == original.name == name
    assert settings.enabled_custom_ops == ({name} if enabled else set())
    assert settings.disabled_custom_ops == (set() if enabled else {name})


@pytest.fixture
def raw_ep4_method(ep4_method):
    if not bridge._uses_raw_experts():
        pytest.skip("requires Core's raw expert OOT path")
    return ep4_method


def test_oot_preprocessed_admission_is_config_specific(monkeypatch, raw_ep4_method):
    from vllm.model_executor.layers.fused_moe import unquantized_fused_moe_method as core

    target = ep4_config(128)
    provider = HcuUnquantizedAiterCompatibility("gfx938")
    monkeypatch.setattr(core.CustomOp, "dispatch_forward", lambda self, **kwargs: None)
    monkeypatch.setattr(
        core, "select_unquantized_moe_backend",
        lambda **kwargs: (core.UnquantizedMoeBackend.AITER, object),
    )
    monkeypatch.setattr(
        core.current_platform, "get_unquantized_aiter_moe_compatibility",
        lambda: provider,
    )
    method = core.UnquantizedFusedMoEMethod
    monkeypatch.setattr(bridge, "get_compatibility", lambda: provider)
    monkeypatch.setattr(bridge, "_raw_layout_support", lambda *a: (True, None))
    selected = method(target)
    assert type(selected) is raw_ep4_method
    assert selected._hcu_raw is provider
    assert selected._hcu_ep_mask and selected.supports_pre_processed_weights
    dense = method(config())
    assert dense._hcu_raw is provider and not dense._hcu_ep_mask
    assert dense.supports_pre_processed_weights


def test_raw_layer_rejects_router_weight_on_input_before_allocation(monkeypatch, raw_ep4_method):
    from types import SimpleNamespace
    from vllm.model_executor.layers.fused_moe import unquantized_fused_moe_method as core

    provider = HcuUnquantizedAiterCompatibility("gfx936")
    monkeypatch.setattr(bridge, "get_compatibility", lambda: provider)
    monkeypatch.setattr(core.CustomOp, "dispatch_forward", lambda self, **kwargs: None)
    parallel = replace(FusedMoEParallelConfig.make_no_parallel(), use_ep=True, ep_size=4,
                       ep_rank=0, all2all_backend="allgather_reducescatter")
    method = core.UnquantizedFusedMoEMethod(config(
        num_local_experts=2, experts_per_token=1, moe_parallel_config=parallel,
    ))
    assert type(method) is raw_ep4_method
    assert method._hcu_raw is provider
    monkeypatch.setattr(core.UnquantizedFusedMoEMethod, "create_weights",
                        lambda *args: pytest.fail("allocated unsupported expert weights"))
    with pytest.raises(ValueError, match="router-weight-on-input"):
        method.create_weights(SimpleNamespace(apply_router_weight_on_input=True))


def test_auto_raw_layer_with_router_weight_reselects_core_triton(monkeypatch, raw_ep4_method):
    from types import SimpleNamespace
    from vllm import envs
    from vllm.model_executor.layers.fused_moe import unquantized_fused_moe_method as core

    provider = HcuUnquantizedAiterCompatibility("gfx936")
    monkeypatch.setattr(envs, "VLLM_ROCM_USE_AITER", True)
    monkeypatch.setattr(envs, "VLLM_ROCM_USE_AITER_MOE", True)
    monkeypatch.setattr(bridge, "get_compatibility", lambda: provider)
    monkeypatch.setattr(core.CustomOp, "dispatch_forward", lambda self, **kwargs: None)
    cfg = config(moe_backend="auto", experts_per_token=1)
    calls = []

    def select(*, moe_config):
        # Asking Core for auto again would still allow AITER via the env flags.
        calls.append(moe_config.moe_backend)
        assert moe_config is not cfg and cfg.moe_backend == "auto"
        return core.UnquantizedMoeBackend.TRITON, object

    monkeypatch.setattr(core, "select_unquantized_moe_backend", select)
    method = core.UnquantizedFusedMoEMethod(cfg)
    assert type(method) is raw_ep4_method and method._hcu_raw is provider
    allocations = []
    monkeypatch.setattr(core.UnquantizedFusedMoEMethod, "create_weights",
                        lambda self, layer: allocations.append(self.unquantized_backend))
    method.create_weights(SimpleNamespace(apply_router_weight_on_input=True))
    assert calls == ["triton"] and allocations == [core.UnquantizedMoeBackend.TRITON]
    assert method._hcu_raw is None and not method._hcu_ep_mask
    assert method.experts_cls is object and method.supports_pre_processed_weights
    assert core.UnquantizedFusedMoEMethod(cfg)._hcu_raw is provider


def test_core_owns_other_preprocessed_capability(monkeypatch, ep4_method):
    from vllm.model_executor.layers.fused_moe import unquantized_fused_moe_method as core

    monkeypatch.setattr(core.CustomOp, "dispatch_forward", lambda self, **kwargs: None)
    for backend in (core.UnquantizedMoeBackend.MOONEP, core.UnquantizedMoeBackend.TRITON):
        monkeypatch.setattr(core, "select_unquantized_moe_backend",
                            lambda **kwargs: (backend, object))
        method = core.UnquantizedFusedMoEMethod(config(moe_backend="triton"))
        assert method._hcu_raw is None
        assert method.supports_pre_processed_weights == (
            backend != core.UnquantizedMoeBackend.MOONEP
        )


@pytest.mark.parametrize("experts", [128, 256])
def test_ep_mask_matches_core_placement(experts):
    from types import SimpleNamespace

    layer = torch.nn.Module()
    placement = torch.full((experts,), -1, dtype=torch.int32)
    placement[1::4] = torch.arange(experts // 4, dtype=torch.int32)
    layer.register_buffer("_expert_map", placement)
    layer.register_buffer("expert_mask", None, persistent=False)
    bridge._install_expert_mask(layer, SimpleNamespace(num_logical_experts=experts))
    assert layer.expert_mask.dtype == torch.int32
    assert layer.expert_mask.shape == (experts + 1,)
    assert torch.equal(layer.expert_mask[:-1], (placement >= 0).int())
    assert layer.expert_mask[-1] == 0
    assert dict(layer.named_buffers())["expert_mask"] is layer.expert_mask
    assert "expert_mask" not in layer.state_dict()


def test_preload_refuses_wrapped_foreign_owner(monkeypatch):
    from functools import wraps
    from hcu_adapter.bridges import vllm_preload as preload
    from vllm.preload import daemon

    original = daemon._run_daemon

    @wraps(original)
    def wrapper(*args, **kwargs):
        return original(*args, **kwargs)

    monkeypatch.setattr(daemon, "_run_daemon", wrapper)
    with pytest.raises(RuntimeError, match="Unexpected vLLM native preload spawn ABI"):
        preload.install_native_preload()
    assert daemon._run_daemon is wrapper


def test_existing_mask_must_match_core_abi():
    from types import SimpleNamespace

    moe = SimpleNamespace(num_logical_experts=128)
    layer = torch.nn.Module()
    layer.register_buffer("_expert_map", torch.arange(128, dtype=torch.int32))
    original = torch.ones(129, dtype=torch.int32)
    original[-1] = 0
    layer.register_buffer("expert_mask", original, persistent=False)
    bridge._install_expert_mask(layer, moe)
    assert layer.expert_mask is original
    layer.expert_mask = original[:-1]
    with pytest.raises(ValueError, match="Core expert mask"):
        bridge._install_expert_mask(layer, moe)


def test_ep4_rejects_stale_mask_provider(monkeypatch, ep4_method):
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor import custom_op

    monkeypatch.setattr(rocm_aiter_ops, "is_fused_moe_enabled", lambda: False)
    monkeypatch.delitem(custom_op.op_registry_oot, "UnquantizedFusedMoEMethod")
    ok, reason = HcuUnquantizedAiterCompatibility("gfx938").supports_config(ep4_config(128))
    assert not ok and "expert_mask" in reason
