# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Compose platform CLI admission with HY4 cache canonicalization; CPU doubles."""
import sys
from types import ModuleType,SimpleNamespace as NS

import pytest

from hcu_adapter.bridges import vllm as bridge
from hcu_adapter.bridges import vllm_cli as cli
from hcu_adapter.bridges import vllm_sparse_flashmla as sparse


@pytest.fixture
def platform(monkeypatch):
    seen=[]
    class RocmPlatform:
        @classmethod
        def apply_config_platform_defaults(cls,cfg):
            seen.append('defaults')

        @classmethod
        def check_and_update_config(cls,cfg):
            seen.append('core')
            assert cfg.cache_config.cache_dtype=='fp8_ds_mla'
    for name in ['vllm','vllm.platforms','vllm.platforms.rocm']:
        module=ModuleType(name);module.__path__=[]
        if name.endswith('rocm'):module.RocmPlatform=RocmPlatform
        monkeypatch.setitem(sys.modules,name,module)
    for name,attrs in {
        'hcu_adapter.bridges.vllm_moe_aiter':{'configure_padding_policy':lambda value:seen.append('padding')},
        'hcu_adapter.bridges.vllm_model_load':{'OFFICIAL_MODEL_LOAD_WORKER':'official.Worker','POST_MODEL_LOAD_WORKER':'post.Worker'},
    }.items():
        module=ModuleType(name);module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules,name,module)
    monkeypatch.setitem(bridge.__dict__,'HcuPlatform',None)
    monkeypatch.setattr(bridge,'require_runtime_healthy',lambda:None)
    monkeypatch.setattr(bridge,'_configure_indexer_kv_dtype',lambda cfg:None)
    monkeypatch.setattr(cli,'_switches',{})
    def validate(cfg):
        seen.append('cli')
        if cfg.additional_config.get('invalid'):raise ValueError('CLI configuration rejected')
    cli.register_config_switch('--test-admission','test_admission',help='test',validate=validate)
    monkeypatch.setattr(sparse,'require_available',lambda:None)
    backend=object()
    monkeypatch.setattr(sparse,'_backend_registry',lambda:NS(AttentionBackendEnum=NS(
        FLASHMLA_SPARSE=NS(get_class=lambda:backend))))
    canonical=ModuleType('vllm.model_executor.layers.attention.mla_attention')
    def canonicalize(owner,dtype):
        assert owner is backend and dtype=='fp8_e4m3'
        seen.append('canonical');return 'fp8_ds_mla'
    canonical._canonicalize_sparse_mla_kv_cache_dtype=canonicalize
    monkeypatch.setitem(sys.modules,canonical.__name__,canonical)
    cfg=NS(attention_config=NS(backend='FLASHMLA_SPARSE'),cache_config=NS(cache_dtype='fp8_e4m3'),
        kernel_config=NS(moe_backend='deep_gemm'),additional_config={},
        parallel_config=NS(worker_cls='custom.Worker',distributed_executor_backend='mp'))
    return bridge._hcu_platform_class(),cfg,seen


def test_cli_admission_and_cache_alias_both_precede_core(platform):
    cls,cfg,seen=platform
    cls.check_and_update_config(cfg)
    assert seen==['cli','canonical','padding','core']


def test_rejected_cli_never_changes_cache_or_reaches_core(platform):
    cls,cfg,seen=platform;cfg.additional_config={'invalid':True}
    with pytest.raises(ValueError,match='CLI configuration rejected'):
        cls.check_and_update_config(cfg)
    assert seen==['cli'] and cfg.cache_config.cache_dtype=='fp8_e4m3'


def test_both_upstream_and_hy4_kill_switches_remain_registered(monkeypatch):
    from hcu_adapter.infra import kill_switch
    names=['hy4_prefill_workspace','vllm_paged_mqa_logits']
    monkeypatch.setenv('HCU_DISABLE_OPS',','.join(names))
    assert all(name in kill_switch.SWITCHES and kill_switch.op_disabled(name) for name in names)


@pytest.mark.parametrize("dcp,method,backend,mode,expected", [
    (2, "mtp", "TRITON_MLA", "mixed", "piecewise"),
    (1, "mtp", "TRITON_MLA", "mixed", "mixed"),
    (2, "mtp", "FLASHMLA", "mixed", "mixed"),
    (2, "mtp", "TRITON_MLA", "none", "none"),
    (2, "draft_model", "TRITON_MLA", "mixed", "mixed"),
])
def test_graph_default_for_sharded_mla_verification(monkeypatch, dcp, method, backend, mode, expected):
    monkeypatch.setitem(sys.modules, "vllm.config",
                        NS(CUDAGraphMode=NS(FULL_AND_PIECEWISE="mixed", PIECEWISE="piecewise")))
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends.registry",
                        NS(AttentionBackendEnum=NS(TRITON_MLA="TRITON_MLA")))
    config = NS(parallel_config=NS(decode_context_parallel_size=dcp),
                speculative_config=NS(method=method, num_speculative_tokens=3),
                model_config=NS(use_mla=True), attention_config=NS(backend=backend),
                compilation_config=NS(cudagraph_mode=mode))
    bridge._configure_036_defaults(config)
    assert config.compilation_config.cudagraph_mode == expected


@pytest.mark.parametrize("case", [
    "auto_fp8", "explicit_fp8", "explicit_mixed", "explicit_full", "explicit_none",
    "auto_mxfp4", "explicit_mxfp4", "no_graph", "gfx938", "not_detected", "other_model",
    "eager", "pcp", "dcp", "monokernel", "breakable_off", "master_off", "reference_off",
    "no_plugin", "legacy",
])
def test_v41_graph_default_follows_resolved_indexer(platform, monkeypatch, case):
    from hcu_adapter.features.dsv41 import v41_fp8_indexer

    cls, cfg, seen = platform
    default = object()
    graph = NS(FULL_AND_PIECEWISE="mixed", PIECEWISE="piecewise")
    monkeypatch.setitem(sys.modules, "vllm.config", NS(CUDAGraphMode=graph))
    monkeypatch.setitem(sys.modules, "vllm.config.utils",
                        NS(is_runtime_default=lambda value: value is default))
    version = "0.33.0" if case == "legacy" else "0.36.0+dtk2610"
    monkeypatch.setattr(bridge, "_installed_vllm_version", lambda: version)
    arch = "gfx938" if case == "gfx938" else "gfx936"
    monkeypatch.setattr(bridge, "detect_hcu",
                        lambda: bridge.HcuDetection(case != "not_detected", arch, "test"))
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0" if case == "master_off" else "1")
    capability = "hcu-v41-fp8-indexer-graph-break"
    report = NS(status=bridge.ExtensionStatus.ACTIVE, capabilities={capability})
    monkeypatch.setattr(bridge, "extension_reports", lambda: () if case == "no_plugin" else (report,))
    monkeypatch.setattr(bridge, "require_extension_healthy", lambda name: seen.append(name))
    monkeypatch.setattr(v41_fp8_indexer, "reference_enabled", lambda: case != "reference_off")

    model_type = "deepseek_v4" if case == "other_model" else "deepseek_v41_text"
    cfg.model_config = NS(hf_text_config=NS(model_type=model_type), enforce_eager=case == "eager")
    cfg.parallel_config.prefill_context_parallel_size = 8 if case == "pcp" else 1
    cfg.parallel_config.decode_context_parallel_size = 2 if case == "dcp" else 1
    cfg.kernel_config.monokernel = case == "monokernel"
    cfg.attention_config.indexer_kv_dtype = {
        "explicit_mxfp4": "mxfp4", "explicit_fp8": "fp8",
    }.get(case, "auto")

    def resolve(fallback):
        dtype = cfg.attention_config.indexer_kv_dtype
        return fallback if dtype == "auto" else dtype

    def resolve_cache(config):
        if case == "auto_mxfp4":
            config.attention_config.indexer_kv_dtype = "mxfp4"

    cfg.attention_config.resolve_indexer_kv_dtype = resolve
    monkeypatch.setattr(bridge, "_configure_indexer_kv_dtype", resolve_cache)
    mode = {"explicit_mixed": "mixed", "explicit_full": "full", "explicit_none": "none"}
    cc = cfg.compilation_config = NS(cudagraph_mode=mode.get(case, default),
                                     use_breakable_cudagraph=case != "breakable_off")
    cls.apply_config_platform_defaults(cfg)
    assert seen == ["defaults"]
    # Mirror Core's O2/O0 default resolution between the two platform hooks.
    if cc.cudagraph_mode is default:
        cc.cudagraph_mode = "none" if case == "no_graph" else "mixed"
    expected = "piecewise" if case in ("auto_fp8", "explicit_fp8") else cc.cudagraph_mode
    cls.check_and_update_config(cfg)
    assert cc.cudagraph_mode == expected
    assert seen[-1] == "core"
    assert not hasattr(cfg, "_hcu_v41_graph_default")


@pytest.mark.parametrize("dcp,pcp,method,asynchronous,full,chosen", [
    (2, 1, "mtp", True, False, True),
    (1, 1, "mtp", True, False, False),
    (2, 2, "mtp", True, False, False),
    (2, 1, "eagle", True, False, False),
    (2, 1, "mtp", False, False, False),
    (2, 1, "mtp", True, True, False),
])
def test_async_dcp_verification_scope(dcp, pcp, method, asynchronous, full, chosen):
    cfg = NS(
        parallel_config=NS(decode_context_parallel_size=dcp, prefill_context_parallel_size=pcp),
        speculative_config=NS(method=method, num_speculative_tokens=3),
        scheduler_config=NS(async_scheduling=asynchronous),
        compilation_config=NS(cudagraph_mode=NS(has_full_cudagraphs=lambda: full)),
    )
    assert bridge._use_dcp_mtp_rows(cfg) is chosen
    assert not bridge._use_dcp_mtp_rows(None)
