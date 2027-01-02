# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""SGLang speculative decoding KV compatibility and allocation guards."""
from __future__ import annotations

import logging
from functools import wraps

import torch

from hcu_adapter.infra import hcu_env, post_import


_AUX_MODULE = "sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state"


def _install_mtp_kv_budget(module):
    """Backport sgl-project/sglang#59892 for the SGLang 1.0.x private draft pools.

    v1.0.1 resolves a path-less pool exactly as v1.0.0 does (off the target
    config, giving up when it reports no NEXTN depth), so both lines take it.
    """
    from sglang.version import __version__

    from hcu_adapter.infra import registry
    from hcu_adapter.infra.kill_switch import op_disabled

    original = getattr(module, "_resolve_eagle_aux_hidden_state", None)
    if (
        __version__.partition("+")[0] not in ("1.0.0", "1.0.1")
        or op_disabled("mtp_kv_budget")
        or original is None
        or getattr(original, "_hcu_mtp_kv_budget", False)
        or not hasattr(module.SpecAuxHiddenStateConfig, "eagle_draft_num_layers")
    ):
        return

    # The public resolver (including cached imports) looks this helper up by name.
    @wraps(original)
    def resolve(*, config, server_args, model_config, spec_algorithm, is_draft_worker):
        original(
            config=config,
            server_args=server_args,
            model_config=model_config,
            spec_algorithm=spec_algorithm,
            is_draft_worker=is_draft_worker,
        )
        if (
            is_draft_worker
            or not spec_algorithm.is_eagle()
            or spec_algorithm.is_eagle3()
            or config.eagle_draft_num_layers is not None
            or config.draft_kv_num_layers is None
            or model_config.num_nextn_predict_layers is not None
            or module.get_spec().speculative_draft_model_path
        ):
            return

        # Only the draft-mode rewrite knows the bundled head's depth and SWA split.
        draft = config.draft_model_config
        config.eagle_draft_num_layers = config.draft_kv_num_layers
        if draft.is_hybrid_swa and not draft.is_compressed_kv_arch:
            config.eagle_draft_swa_num_layers = len(draft.swa_attention_layer_ids)

    resolve._hcu_mtp_kv_budget = True
    registry.register(
        "platform_detect", "spec-mtp-kv-budget",
        target=f"{_AUX_MODULE}._resolve_eagle_aux_hidden_state",
        mechanism=registry.MECH_REBIND,
        detail="Budget private EAGLE KV from the bundled MTP draft configuration",
    )
    module._resolve_eagle_aux_hidden_state = resolve


def _install_idle_verify_metadata(verify_type):
    from hcu_adapter.infra import registry
    from hcu_adapter.infra.kill_switch import op_disabled

    if op_disabled("nextn_idle_metadata") or hasattr(verify_type, "kv_indptr"):
        return False
    registry.register(
        "platform_detect", "spec-idle-kv-metadata",
        target="sglang.srt.speculative.eagle_info.EagleVerifyInput.kv_indptr",
        mechanism=registry.MECH_REBIND,
        detail="missing optional decode metadata defaults to None",
    )
    verify_type.kv_indptr = None
    return True


def install(_he=None) -> None:
    if torch.version.hip is not None:
        post_import.on_module_loaded(_AUX_MODULE, _install_mtp_kv_budget)

    # 14. Spec-decode KV-loc safety (2026-10-17): stock v0.5.21's
    #     get_last_loc dispatcher routes is_cuda-semantics stacks to
    #     get_last_loc_triton -- the kernel whose own in-tree comment
    #     documents a Triton HIP miscompile (mixed-width int32->int64
    #     store) producing OUT-OF-RANGE last_loc values under EAGLE +
    #     page_size>1. GLM-5.3 MTP serving on this stack showed exactly
    #     that signature (accept len ~1.0 + target hidden drift +
    #     run-to-run nondeterminism; bisected green without MTP).
    #     sglang-das fixes it for hcu via their hcu_get_last_loc; here we
    #     rebind to the pure-torch variant (same math, page-agnostic).
    #     HCU_SPEC_LOC_SAFE=0 restores stock dispatch.
    if hcu_env.resolve("HCU_SPEC_LOC_SAFE")[0] == "1" and torch.version.hip:
        try:
            from sglang.srt.mem_cache import allocation as _alloc

            _alloc.get_last_loc = _alloc.get_last_loc_torch
            logging.getLogger("hcu.adapter").info(
                "HCU adapter: spec-decode get_last_loc -> torch (EAGLE+page>1"
                " out-of-range last_loc guard)"
            )
        except Exception:
            logging.getLogger("hcu.adapter").warning(
                "HCU adapter: spec-loc safe routing not installed",
                exc_info=True,
            )

    # DSV4 CT-int8 q/kv scales must use the existing fused loader arm.
    # Extend its endswith arguments at runtime after operator/vendor setup.
    try:
        from hcu_adapter.features.dsv4 import dsv4_wqkv_scale_patch

        dsv4_wqkv_scale_patch.install()
    except Exception:
        logging.getLogger("hcu.adapter").warning(
            "HCU adapter: DSV4 CT scale loader not installed", exc_info=True,
        )

    # HYV4 load_weights renames every .weight_scale to fp8 _inv; CT int8
    # keeps .weight_scale. Class-local loader wrapper, no source writes.
    try:
        from hcu_adapter.features.dsv4 import hyv4_ct_scale_patch

        hyv4_ct_scale_patch.install()
    except Exception:
        logging.getLogger("hcu.adapter").warning(
            "HCU adapter: HYV4 CT scale naming not installed", exc_info=True,
        )

    # Import quantization only after operator/vendor setup. The original
    # loader receives a private cast interface; community files stay intact.
    try:
        from hcu_adapter.features.dsv4 import fp4_expert_load

        fp4_expert_load.install()
    except Exception:
        logging.getLogger("hcu.adapter").warning(
            "HCU adapter: FP4 expert runtime loader not installed", exc_info=True,
        )

    # EP token padding needs a reserved request row in V4.1 metadata.
    try:
        from hcu_adapter.features.dsv41 import dsv41_request_indices

        dsv41_request_indices.install()
    except Exception:
        logging.getLogger("hcu.adapter").warning(
            "HCU adapter: V4.1 padded request indices not installed",
            exc_info=True,
        )

    # Import speculative scheduling only after operator/vendor setup.
    # Private metadata allocation preserves community source and aliases.
    try:
        from hcu_adapter import eagle_hcu_sampling

        eagle_hcu_sampling.install()
    except Exception:
        logging.getLogger("hcu.adapter").warning(
            "HCU adapter: native HCU MTP sampling policy not installed", exc_info=True,
        )

    # Idle verify objects carry no kv_indptr on this stack; default it to
    # None so the attention backend builds the ordinary KV index instead
    # of raising AttributeError (#149 nextn fix, 2026-11-19).
    try:
        if torch.version.hip is not None:
            from sglang.srt.speculative.eagle_info import EagleVerifyInput

            if _install_idle_verify_metadata(EagleVerifyInput):
                logging.getLogger("hcu.adapter").warning(
                    "HCU adapter: absent idle verify KV metadata defaults to None", extra={"once_per_service": True}
                )
    except Exception:
        logging.getLogger("hcu.adapter").warning(
            "HCU adapter: idle verify metadata not installed", exc_info=True,
        )
