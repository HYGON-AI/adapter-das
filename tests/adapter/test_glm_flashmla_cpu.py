# SPDX-License-Identifier: Apache-2.0
"""CPU-only production configuration and DSA dispatch contracts; no native qualification."""
from __future__ import annotations

import ast
from contextlib import nullcontext
import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
from hcu_adapter.features.dsa import glm_flashmla
_fixtures = runpy.run_path(str(Path(__file__).with_name("test_vllm_glm_flashmla.py")))
config = _fixtures["config"]


def test_core_v32_channel_int4_indexer_keeps_native_architecture(monkeypatch):
    from hcu_adapter.bridges import vllm
    from hcu_adapter.features.dsa import glm_sparse_indexer as indexer
    from hcu_adapter.infra import hcu_env

    # Core 0.36 constructs the platform V32 model without the 0.33 rewrite.
    cfg = _fixtures["_channel_int4_config"]()
    hf = cfg.model_config.hf_text_config
    pc = cfg.parallel_config
    device = NS(detected=True, architecture="gfx936")
    monkeypatch.setattr(vllm, "detect_hcu", lambda: device)
    monkeypatch.setattr(hcu_env, "vllm_custom_ops_allowed", lambda: True)
    assert indexer.matches(cfg)
    assert cfg.model_config.hf_config is hf
    assert hf.architectures == ["GlmMoeDsaForCausalLM"]
    for obj, key, value in (
        (device, "architecture", "gfx938"), (device, "detected", False),
        (pc, "tensor_parallel_size", 4), (pc, "pipeline_parallel_size", 2),
        (pc, "data_parallel_size", 2), (pc, "enable_expert_parallel", True),
        (pc, "prefill_context_parallel_size", 8), (pc, "decode_context_parallel_size", 2),
        (cfg, "speculative_config", object()), (hf, "num_hidden_layers", 77),
        (hf, "index_topk", 1024), (hf, "model_type", "deepseek_v32"),
        (cfg.attention_config, "hisparse_config", object()),
        (cfg.attention_config, "backend", "TRITON_MLA"),
        (cfg.cache_config, "cache_dtype", "auto"),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, key, value)
            assert not indexer.matches(cfg), key
    monkeypatch.setattr(hcu_env, "vllm_custom_ops_allowed", lambda: False)
    assert not indexer.matches(cfg)


@pytest.mark.parametrize("arch", ["gfx936", "gfx938"])
def test_ep_mtp_uses_private_core_configs(monkeypatch, arch):
    monkeypatch.setattr(glm_flashmla, "_require_provider", lambda: None)
    cfg = config()
    cfg.parallel_config.enable_expert_parallel = True
    original = cfg.model_config.hf_config
    draft = NS(architectures=["DeepseekV32MTPModel"])
    cfg.speculative_config = NS(method="mtp", num_speculative_tokens=3,
        draft_model_config=NS(hf_config=draft, hf_text_config=draft))
    glm_flashmla.configure(cfg, arch)
    assert original.architectures == ["GlmMoeDsaForCausalLM"]
    assert draft.architectures == ["DeepseekV32MTPModel"]
    selected = cfg.speculative_config.draft_model_config
    assert selected.hf_config is selected.hf_text_config
    assert selected.hf_config is not draft
    assert selected.hf_config.architectures == ["DeepSeekMTPModel"]


def test_mtp_decode_calls_real_adapter_closure_with_shuffle():
    from hcu_adapter.features.dsa import glm_sparse_indexer
    source = Path(glm_sparse_indexer.__file__).read_text()
    fn = next(n for n in ast.walk(ast.parse(source))
              if isinstance(n, ast.FunctionDef) and n.name == "decode_logits")
    calls = []
    namespace = {"has_layout": True, "core": NS(rocm_fp8_paged_mqa_logits_triton=
        lambda *args, **kwargs: calls.append((args, kwargs)) or "mtp"),
        "paged_logits": lambda *args: calls.append(args) or "single"}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "<production-decode>", "exec"), namespace)
    decode = namespace["decode_logits"]
    q = NS(shape=(2, 4, 32, 128))
    lengths = object()
    assert decode(q, "cache", "weights", lengths, "tables", None, 32768) == "mtp"
    assert calls[0][0] == (q, "cache", "weights", lengths, "tables", 32768)
    assert calls[0][1] == {"cache_layout": "SHUFFLE"}
    namespace["has_layout"] = False
    namespace["core"]._decode_logits_workspace = lambda rows, width: (rows, width)
    namespace["paged_logits"] = lambda *args, out: (args, out)
    args, workspace = decode(q, "cache", "weights", lengths, "tables", None, 1048576)
    assert args == (q, "cache", "weights", lengths, "tables", 1048576)
    assert workspace == (8, 1048576)
    single = NS(shape=(64, 1, 32, 128))
    assert decode(single, "cache", "weights", lengths, "tables", None, 256)[1] == (64, 256)
    with pytest.raises(RuntimeError, match="SHUFFLE"):
        decode(q, None, None, None, None, None, 32768, cache_layout="NORMAL")
    with pytest.raises(RuntimeError, match="compress_ratio"):
        decode(q, None, None, None, None, None, 32768, compress_ratio=2)

def _core_method(path, name, owner=None, **namespace):
    """Exercise the checked-out implementation without importing its GPU stack."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    if owner:
        tree = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner)
    fn, = (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    fn.decorator_list = []
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def test_selected_draft_matches_real_core_tuple_contract(monkeypatch):
    if not os.environ.get("VLLM_TARGET_ROOT"):
        pytest.skip("requires explicit Core checkout for real MTP contract")
    core = Path(os.environ["VLLM_TARGET_ROOT"]) / "vllm"
    monkeypatch.setattr(glm_flashmla, "_require_provider", lambda: None)
    cfg = config()
    draft = NS(architectures=["DeepseekV32MTPModel"])
    cfg.speculative_config = NS(method="mtp", num_speculative_tokens=3,
        draft_model_config=NS(hf_config=draft, hf_text_config=draft))
    glm_flashmla.configure(cfg, "gfx936")
    proposer = NS(method="mtp",
        draft_model_config=cfg.speculative_config.draft_model_config)
    legacy = core / "v1/spec_decode/llm_base_proposer.py"
    if legacy.is_file():
        assert _core_method(legacy, "model_returns_tuple")(proposer) is True
    else:
        # v0.36 consumes the actual draft return value instead of predicting
        # its type from the architecture. Keep logits and feedback distinct.
        assert proposer.draft_model_config.hf_config.architectures == ["DeepSeekMTPModel"]
        runner = _core_method(
            core / "v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py",
            "_run_model", "TargetDependentARSpeculator",
            CUDAGraphMode=NS(NONE=0, PIECEWISE=1), BatchDescriptor=NS,
            set_forward_context=lambda *a, **kw: nullcontext(),
        )
        logits, feedback = object(), object()
        stub = NS(model=lambda *args: (logits, feedback))
        # The v0.33 Adapter route and the native v0.36 ROCm route have
        # different model owners. Verify both wrappers against the same runner.
        for module, owner in (("model_executor/models/deepseek_mtp.py", "DeepSeekMTP"),
                              ("models/deepseek_v32/amd/mtp.py", "DeepseekV32MTP")):
            forward = _core_method(core / module, "forward", owner)
            worker = NS(model=lambda **kw: forward(stub, **kw), vllm_config=cfg,
                        input_buffers=NS(input_ids=[1], positions=[0]), hidden_states=[1],
                        pcp_manager=None, supports_mm_inputs=False)
            assert runner(worker, 1, None, None, None) == (logits, feedback)
    assert proposer.draft_model_config.hf_config is not draft
    assert draft.architectures == ["DeepseekV32MTPModel"]


def test_foreign_draft_rejected_before_mutation(monkeypatch):
    monkeypatch.setattr(glm_flashmla, "_require_provider", lambda: pytest.fail("unexpected probe"))
    cfg = config()
    original = cfg.model_config.hf_config
    draft = NS(architectures=["ForeignDraft"])
    cfg.speculative_config = NS(method="mtp", num_speculative_tokens=3,
        draft_model_config=NS(hf_config=draft, hf_text_config=draft))
    with pytest.raises(ValueError, match="supported Core DeepSeek draft"):
        glm_flashmla.configure(cfg, "gfx936")
    assert cfg.model_config.hf_config is original
    assert draft.architectures == ["ForeignDraft"]


def test_selected_draft_registry_source_avoids_platform_v32_owner(monkeypatch):
    """Audit real Core registry/source, without claiming native/model execution."""
    if not os.environ.get("VLLM_TARGET_ROOT"):
        pytest.skip("requires explicit Core checkout")
    core = Path(os.environ["VLLM_TARGET_ROOT"])
    monkeypatch.setattr(glm_flashmla, "_require_provider", lambda: None)
    cfg = config()
    draft = NS(architectures=["DeepseekV32MTPModel"])
    cfg.speculative_config = NS(method="mtp", num_speculative_tokens=3,
        draft_model_config=NS(hf_config=draft, hf_text_config=draft))
    glm_flashmla.configure(cfg, "gfx936")
    selected = cfg.speculative_config.draft_model_config.hf_config.architectures[0]
    registry = ast.parse((core / "vllm/model_executor/models/registry.py").read_text(encoding="utf-8"))
    entries = {key.value: ast.literal_eval(value)
        for node in ast.walk(registry) if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values)
        if isinstance(key, ast.Constant) and key.value in (selected, "DeepseekV32MTPModel")}
    assert entries[selected] == ("deepseek_mtp", "DeepSeekMTP")
    assert entries["DeepseekV32MTPModel"][0] == "vllm.models.deepseek_v32"
    source = (core / "vllm/model_executor/models/deepseek_mtp.py").read_text(encoding="utf-8")
    assert "DeepseekV2DecoderLayer(" in source
    assert "ROCMAiterMLASparseBackend" not in source
    # A packed row must remain 656 bytes; an accidental 576-byte view may
    # either fail (100 pages) or silently change the record count (99 pages).
    for pages in (99, 100):
        rows = pages * 64
        packed_bytes = rows * (512 + 4 * 4 + 64 * 2)
        assert packed_bytes == rows * 656
        assert packed_bytes % 576 != 0 or packed_bytes // 576 != rows


@pytest.mark.parametrize("explicit", [False, True])
def test_draft_keeps_packed_flashmla_backend(monkeypatch, explicit):
    from dataclasses import make_dataclass, replace
    if not os.environ.get("VLLM_TARGET_ROOT"):
        pytest.skip("requires explicit Core checkout")
    cfg = config()
    hf = NS(architectures=["DeepseekV32MTPModel"])
    spec = NS(method="mtp", num_speculative_tokens=3,
        draft_model_config=NS(hf_config=hf, hf_text_config=hf),
        attention_backend="FLASHMLA_SPARSE" if explicit else None,
        moe_backend=None, kv_cache_dtype=None)
    cfg.speculative_config = spec
    monkeypatch.setattr(glm_flashmla, "_require_provider", lambda: None)
    core = Path(os.environ["VLLM_TARGET_ROOT"]) / "vllm"
    legacy = core / "v1/spec_decode/llm_base_proposer.py"
    Attention = make_dataclass("Attention", ["backend"])
    Config = make_dataclass("Config", ["attention_config"])
    original = Config(Attention("FLASHMLA_SPARSE"))
    if legacy.is_file():
        glm_flashmla.configure(cfg, "gfx936")
        create = _core_method(legacy, "_create_draft_vllm_config", replace=replace)
        result = create(NS(speculative_config=spec, vllm_config=original))
    else:
        # v0.36 leaves the GLM model architecture to Core. Its MTP loader
        # inherits target attention unless an explicit override is supplied.
        from hcu_adapter.bridges.vllm import _configure_036_defaults
        from hcu_adapter.bridges.vllm_sparse_flashmla import configure_cache_dtype
        configure_cache_dtype(cfg)
        _configure_036_defaults(cfg)
        assert cfg.cache_config.cache_dtype == "fp8_ds_mla"
        assert spec.draft_model_config.hf_config is hf
        path = core / "config/speculative.py"
        overrides, = (ast.literal_eval(n.value)
                      for n in ast.parse(path.read_text(encoding="utf-8")).body
                      if isinstance(n, ast.Assign)
                      and getattr(n.targets[0], "id", None) == "_DRAFT_VLLM_CONFIG_OVERRIDES")
        apply = _core_method(path, "apply_draft_overrides", "SpeculativeConfig",
                             replace=replace, _DRAFT_VLLM_CONFIG_OVERRIDES=overrides)
        spec.apply_draft_eplb_overrides = lambda value: value
        result = apply(spec, original)
        assert (result.attention_config is original.attention_config) is (not explicit)
    assert result.attention_config.backend == "FLASHMLA_SPARSE"
    if legacy.is_file():
        assert result.attention_config is not original.attention_config
    assert original.attention_config.backend == "FLASHMLA_SPARSE"


@pytest.mark.parametrize("arch", ["gfx936", "gfx938"])
@pytest.mark.parametrize("family", ["glm_moe_dsa", "deepseek_mtp"])
@pytest.mark.parametrize("quant", ["hcu_channel_w4a8", "compressed-tensors", "slimquant_w4a8"])
def test_packed_glm_dsa_uses_the_same_indexer_for_target_and_draft(monkeypatch, family, quant, arch):
    from hcu_adapter.bridges import vllm
    from hcu_adapter.features.dsa import glm_sparse_indexer as indexer
    from hcu_adapter.infra import hcu_env

    text = NS(model_type=family, index_n_heads=32, index_head_dim=128, index_topk=2048)
    target = NS(hf_config=NS(model_type="glm_moe_dsa"))
    model = NS(hf_config=text, hf_text_config=text, quantization=quant)
    parallel = NS(prefill_context_parallel_size=1, decode_context_parallel_size=1)
    cfg = NS(model_config=model, parallel_config=parallel,
             quant_config=NS(quant_format="int-quantized"),
             attention_config=NS(backend=NS(name="FLASHMLA_SPARSE"), hisparse_config=None),
             cache_config=NS(cache_dtype="fp8_ds_mla"),
             speculative_config=NS(target_model_config=target))
    device = NS(detected=True, architecture=arch)
    monkeypatch.setattr(vllm, "detect_hcu", lambda: device)
    monkeypatch.setattr(hcu_env, "vllm_custom_ops_allowed", lambda: True)
    assert indexer.matches(cfg)
    parallel.prefill_context_parallel_size = 8
    assert indexer.matches(cfg)
    if quant in ("compressed-tensors", "slimquant_w4a8"):
        for obj, key, value in (
            (cfg, "quant_config", None),
            (cfg.quant_config, "quant_format", "float-quantized"),
            (cfg.attention_config, "backend", "TRITON_MLA"),
            (cfg.attention_config, "hisparse_config", object()),
            (cfg.cache_config, "cache_dtype", "fp8_e4m3"),
        ):
            with monkeypatch.context() as patch:
                patch.setattr(obj, key, value)
                assert not indexer.matches(cfg)
    for obj, key, value in (
        (text, "index_topk", 1024), (text, "index_head_dim", 64),
        (text, "index_n_heads", 16), (model, "quantization", "fp8"),
        (device, "architecture", "gfx928"), (model, "quantization", "slimquant_w8a8"),

        (parallel, "decode_context_parallel_size", 2),
        (text if family == "glm_moe_dsa" else target.hf_config, "model_type", "deepseek_v32"),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, key, value)
            assert not indexer.matches(cfg)
    monkeypatch.setattr(hcu_env, "vllm_custom_ops_allowed", lambda: False)
    assert not indexer.matches(cfg)


@pytest.mark.parametrize("quant", ["hcu_channel_w4a8", "compressed-tensors", "slimquant_w4a8"])
def test_packed_glm_pcp_prepare_requires_core_k_insert(monkeypatch, quant):
    from hcu_adapter.features.dsa import glm_sparse_indexer as indexer

    cfg = config()
    cfg.model_config.quantization = quant
    if quant in ("compressed-tensors", "slimquant_w4a8"):
        cfg.quant_config = NS(quant_format="int-quantized")
    cfg.parallel_config.prefill_context_parallel_size = 8
    cfg.compilation_config = NS(splitting_ops=[], use_inductor_graph_partition=False)
    layer = NS(compress_ratio=1, topk_tokens=2048, head_dim=128, use_fp4_cache=False,
               quant_block_size=128, scale_fmt="ue8m0", candidate_blocks=None,
               candidate_block_size=0, candidate_write=False, dcp_world_size=1,
               use_pcp=True, skip_k_cache_insert=True)
    monkeypatch.setitem(sys.modules, "vllm.platforms", NS(current_platform=NS(dispatch_key="CUDA")))
    core = NS(rocm_aiter_sparse_attn_indexer=lambda *, use_pcp, pcp_shard_decode_requests: None)
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.ops", NS(rocm_aiter_mla_sparse=core))
    registrations = []
    monkeypatch.setattr(indexer, "_register", registrations.append)

    # V32 gathers K before Core inserts it. A fused rank-local write is invalid in PCP.
    with pytest.raises(ValueError, match="Core K insertion"):
        indexer.prepare(layer, cfg)
    layer.skip_k_cache_insert = False
    with monkeypatch.context() as patch:
        patch.setattr(core, "rocm_aiter_sparse_attn_indexer", lambda *, use_pcp: None)
        with pytest.raises(ValueError, match="parallel indexer ABI"):
            indexer.prepare(layer, cfg)
    assert not registrations and not cfg.compilation_config.splitting_ops
    indexer.prepare(layer, cfg)
    assert registrations == ["CUDA"]
    assert cfg.compilation_config.splitting_ops == ["vllm::" + glm_flashmla.OP_NAME]


@pytest.mark.parametrize("shard", [False, True])
def test_glm_indexer_uses_core_pcp_gather_only_for_pcp(shard):
    from hcu_adapter.features.dsa.glm_sparse_indexer import _pcp_options

    assert _pcp_options(False, shard) == {}
    assert _pcp_options(True, shard) == dict(use_pcp=True, pcp_shard_decode_requests=shard)
