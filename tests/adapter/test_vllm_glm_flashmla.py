"""GLM FlashMLA startup admission and configuration ownership."""
from types import SimpleNamespace as NS

import pytest

from hcu_adapter.features.dsa import glm_flashmla


def config(backend="FLASHMLA_SPARSE", model_type="glm_moe_dsa"):
    hf = NS(model_type=model_type, architectures=["GlmMoeDsaForCausalLM"],
            index_n_heads=32, index_topk=2048, index_head_dim=128)
    return NS(
        model_config=NS(hf_config=hf, hf_text_config=hf, quantization="slimquant_w4a8"),
        attention_config=NS(backend=backend, hisparse_config=None),
        cache_config=NS(cache_dtype="fp8_ds_mla"),
        load_config=NS(load_format="auto", safetensors_load_strategy=None),
        parallel_config=NS(prefill_context_parallel_size=1, decode_context_parallel_size=1,
                           data_parallel_size=1, enable_expert_parallel=False),
        compilation_config=NS(inductor_compile_config={}),
        speculative_config=None,
    )


def _channel_int4_config():
    cfg = config()
    cfg.model_config.quantization = "glm53-channel-int4"
    hf = cfg.model_config.hf_text_config
    hf.hidden_size, hf.n_routed_experts, hf.moe_intermediate_size = 6144, 256, 2048
    hf.num_hidden_layers = 78
    cfg.parallel_config.tensor_parallel_size = 8
    cfg.parallel_config.pipeline_parallel_size = 1
    return cfg


def test_glm53_channel_int4_routes_to_core_with_hcu_indexer(monkeypatch):
    from hcu_adapter.features.dsa import glm_sparse_indexer

    monkeypatch.setattr(glm_flashmla, "_require_provider", lambda: None)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.delenv("VLLM_DISABLE_COMPILE_CACHE", raising=False)
    cfg = _channel_int4_config()
    original = cfg.model_config.hf_config
    glm_flashmla.configure(cfg, "gfx936")
    assert glm_sparse_indexer.matches(cfg)
    assert cfg.model_config.hf_text_config is cfg.model_config.hf_config
    assert original.architectures == ["GlmMoeDsaForCausalLM"]
    assert cfg.model_config.quantization == "glm53-channel-int4"
    assert cfg.load_config.safetensors_load_strategy == "eager"


@pytest.mark.parametrize("case", [
    "master", "architecture", "other_quant", "flash", "mtp", "tp", "ep", "pp",
    "layers", "hidden", "experts", "intermediate", "backend",
])
def test_glm53_channel_int4_exclusions_preserve_core(monkeypatch, case):
    monkeypatch.setattr(glm_flashmla, "_require_provider", lambda: pytest.fail("unexpected binding"))
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0" if case == "master" else "1")
    cfg = _channel_int4_config()
    hf = cfg.model_config.hf_config
    if case not in ("master", "architecture"):
        obj, name, value = {
            "other_quant": (cfg.model_config, "quantization", "compressed-tensors"),
            "flash": (hf, "model_type", "glm5_next_text"),
            "mtp": (cfg, "speculative_config", object()),
            "tp": (cfg.parallel_config, "tensor_parallel_size", 4),
            "ep": (cfg.parallel_config, "enable_expert_parallel", True),
            "pp": (cfg.parallel_config, "pipeline_parallel_size", 2),
            "layers": (hf, "num_hidden_layers", 45),
            "hidden": (hf, "hidden_size", 4096),
            "experts": (hf, "n_routed_experts", 288),
            "intermediate": (hf, "moe_intermediate_size", 512),
            "backend": (cfg.attention_config, "backend", "ROCM_AITER_MLA_SPARSE"),
        }[case]
        setattr(obj, name, value)
    glm_flashmla.configure(cfg, "gfx938" if case == "architecture" else "gfx936")
    assert cfg.model_config.hf_config is hf
    assert cfg.load_config.safetensors_load_strategy is None


@pytest.mark.parametrize("arch", ["gfx936", "gfx938"])
def test_only_matching_glm_uses_packaged_flashmla_route(monkeypatch, arch):
    calls = []
    monkeypatch.setattr(glm_flashmla, "_require_provider", lambda: calls.append("provider"))
    monkeypatch.delenv("VLLM_DISABLE_COMPILE_CACHE", raising=False)
    cfg = config()
    original = cfg.model_config.hf_config
    cfg.compilation_config.inductor_compile_config["combo_kernels"] = True
    glm_flashmla.configure(cfg, arch)
    assert cfg.model_config.hf_config.architectures == [glm_flashmla.ARCH]
    assert original.architectures == ["GlmMoeDsaForCausalLM"]
    assert cfg.model_config.hf_config is cfg.model_config.hf_text_config
    assert calls == ["provider"]
    assert cfg.compilation_config.inductor_compile_config == {
        "combo_kernels": False, "benchmark_combo_kernel": False,
    }


@pytest.mark.parametrize("arch,backend,model", [
    ("gfx92a", "FLASHMLA_SPARSE", "glm_moe_dsa"),
    ("gfx936", "ROCM_AITER_MLA_SPARSE", "glm_moe_dsa"),
    ("gfx938", "FLASHMLA_SPARSE", "deepseek_v32"),
])
def test_other_deployments_keep_original_architecture(monkeypatch, arch, backend, model):
    monkeypatch.setattr(glm_flashmla, "_require_provider", lambda: pytest.fail("unexpected probe"))
    cfg = config(backend, model)
    glm_flashmla.configure(cfg, arch)
    assert cfg.model_config.hf_config.architectures == ["GlmMoeDsaForCausalLM"]
    assert cfg.compilation_config.inductor_compile_config == {}


def test_unsupported_speculation_is_rejected_before_config_mutation(monkeypatch):
    monkeypatch.setattr(glm_flashmla, "_require_provider", lambda: pytest.fail("unexpected probe"))
    cfg = config()
    cfg.speculative_config = object()
    with pytest.raises(ValueError, match="speculative"):
        glm_flashmla.configure(cfg, "gfx936")
    assert cfg.model_config.hf_config.architectures == ["GlmMoeDsaForCausalLM"]


def test_resolved_indexer_split_preserves_another_config():
    stock = ["vllm::sparse_attn_indexer"]
    cfg = config()
    cfg.compilation_config.splitting_ops = stock
    cfg.compilation_config.use_inductor_graph_partition = False
    glm_flashmla.add_indexer_split(cfg.compilation_config)
    glm_flashmla.add_indexer_split(cfg.compilation_config)
    assert stock == ["vllm::sparse_attn_indexer"]
    assert cfg.compilation_config.splitting_ops == [*stock, "vllm::" + glm_flashmla.OP_NAME]


def test_glm_selects_core_generic_model_with_existing_indexer_owner(monkeypatch):
    import sys
    from types import ModuleType

    registry = NS(get_supported_archs=lambda: {"GlmMoeDsaForCausalLM"})
    registered = {}
    registry.register_model = registered.__setitem__
    module = ModuleType("vllm")
    module.ModelRegistry = registry
    monkeypatch.setitem(sys.modules, "vllm", module)
    monkeypatch.setattr(glm_flashmla, "_registered", False)
    glm_flashmla.register_model()
    assert registered == {
        glm_flashmla.ARCH: "vllm.model_executor.models.deepseek_v2:GlmMoeDsaForCausalLM",
    }


@pytest.mark.parametrize("requested,expected", [(None, "eager"), ("prefetch", "prefetch")])
def test_default_glm_checkpoint_read_preserves_explicit_strategy(monkeypatch, requested, expected):
    monkeypatch.setattr(glm_flashmla, "_require_provider", lambda: None)
    cfg = config()
    cfg.load_config.safetensors_load_strategy = requested
    glm_flashmla.configure(cfg, "gfx936")
    assert cfg.load_config.safetensors_load_strategy == expected



@pytest.mark.parametrize("kind", ["glm_loop_text", "glm_loop_mtp"])
@pytest.mark.parametrize("arch", ["gfx936", "gfx938"])
def test_loop_indexer_requires_matching_shape_and_master(monkeypatch, kind, arch):
    from hcu_adapter.bridges import vllm
    from hcu_adapter.features.dsa import glm_sparse_indexer

    monkeypatch.setattr(vllm, "detect_hcu", lambda: NS(detected=True, architecture=arch))
    cfg = config(model_type=kind)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    assert glm_sparse_indexer.matches(cfg)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert not glm_sparse_indexer.matches(cfg)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    cfg.model_config.hf_text_config.index_n_heads = 64
    assert not glm_sparse_indexer.matches(cfg)
    assert not glm_sparse_indexer.matches(config(model_type="unrelated"))
