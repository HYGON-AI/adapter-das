# SPDX-License-Identifier: Apache-2.0
"""GLM Loop text IFB contracts shared by config, loader and workers."""
from copy import deepcopy

FORMAT = "glm54_ifb"
DIRECT = "glm54_direct"
IFB_DIRECT = "glm54_ifb_direct"
IFB_FORMATS = (FORMAT, IFB_DIRECT)
PHASE_FORMATS = ("glm54_ipc", DIRECT)
DRAFT_ARCH = "Glm54MTPModel"
WINDOW = 128
SLOTS = 106
DRAFT = 78  # Physical index, independent of the 28 repeated execution slots.
SPLIT_OP = "vllm::glm54_ifb_attention"


def slot_plan(indexers):
    """Return (weight, cache source, index-producing slot) for each layer."""
    if len(indexers) != DRAFT or indexers[0] != "full" or indexers[26] != "full":
        raise ValueError("Invalid GLM54 physical indexer layout")
    result = []
    for slot in range(SLOTS):
        weight = slot if slot < 54 else slot - 28
        if 54 <= slot < 82:
            result.append((weight, weight, result[weight][2]))
        else:
            if indexers[weight] == "full":
                selected = slot
            elif indexers[weight] != "shared":
                raise ValueError("Unknown GLM54 indexer")
            result.append((weight, slot, selected))
    return result


def check_spec(spec, cfg=None):
    if spec is None:
        return
    wide = (cfg is not None and fast_hisparse(cfg) and cfg.additional_config.get("glm54_hs_wide")
            and cfg.scheduler_config.max_num_seqs == 8 and cfg.load_config.load_format == "glm54_ipc")
    if (spec.method != "mtp" or spec.num_speculative_tokens not in ((3, 5) if wide else (3,))
            or spec.draft_model_config is None
            or spec.draft_model_config.hf_config.architectures != [DRAFT_ARCH]
            or spec.draft_load_config is not None):
        raise ValueError("GLM54 requires its own MTP3, or MTP5 with 8 wide HiSparse owners")


def draft_config(config):
    """vLLM 0.33 uses the deepseek_mtp config family for single-layer MTP."""
    if getattr(config, "glm54_predictors", None) != 1:
        raise ValueError("GLM54 MTP requires exactly one prediction layer")
    draft = deepcopy(config)
    draft.update(dict(model_type="deepseek_mtp", architectures=[DRAFT_ARCH],
                      num_hidden_layers=DRAFT, num_nextn_predict_layers=1, n_predict=1))
    return draft


def hisparse(cfg):
    return bool((getattr(cfg, "additional_config", None) or {}).get("glm54_hisparse", False))


def fast_hisparse(cfg):
    return hisparse(cfg) and bool(cfg.additional_config.get("glm54_hs_fast", False))


def fake_decode(cfg):
    transfer = getattr(cfg, "kv_transfer_config", None)
    return (getattr(transfer, "kv_connector", None) == "Glm54DecodeBenchConnector"
            and getattr(transfer, "kv_connector_module_path", None) == __package__ + ".decode_bench")


def configure(cfg, mode):
    if mode != "dp" or cfg.lora_config is not None:
        raise ValueError("GLM54 IFB requires DP8 EP8 without LoRA")
    # UBatchWrapper constructs new forward contexts with no sliced segments.
    if cfg.parallel_config.use_ubatching:
        raise ValueError("GLM54 IFB does not support DBO or --ubatch-size > 1")
    # Index keys are addressed by physical slot outside the registered KV
    # tensors. A connector cannot restore them when moving the corresponding KV.
    if cfg.kv_transfer_config is not None or cfg.cache_config.kv_offloading_size is not None:
        raise ValueError("GLM54 IFB cannot transfer or offload KV without its DSA index")
    check_spec(cfg.speculative_config)
    cc = cfg.compilation_config
    # Run the page-dependent attention boundary on live metadata. vLLM can
    # replay the shape-bucketed projections and EP kernels between boundaries.
    if not cfg.model_config.enforce_eager:
        # Embedding lookup precedes the compiled stack and returns fresh storage.
        cc.cudagraph_copy_inputs = True
        if cc.splitting_ops is None:
            cc.splitting_ops = [*cc._attention_ops, SPLIT_OP]
        elif SPLIT_OP not in cc.splitting_ops:
            raise ValueError("GLM54 IFB needs the GLM attention graph boundary")
        if cc.cudagraph_capture_sizes is None and cc.max_cudagraph_capture_size is None:
            limit = cfg.scheduler_config.max_num_batched_tokens
            cc.cudagraph_capture_sizes = [n for n in (1, 2, 4, 8, 16, 32, 64, 128, 256) if n <= limit]
