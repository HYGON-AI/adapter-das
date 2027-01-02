# SPDX-License-Identifier: Apache-2.0
"""DTK DeepGEMM non-MX paged MQA for row-major FP8 keys and page-tail scales."""
from functools import lru_cache
from inspect import signature
import logging
from threading import Lock

_reported = set()
_report_lock = Lock()


def _report_dispatch(query, fallback=None, *, core_inputs=None):
    """Keep configuration in the registry and report completed eager calls separately."""
    import torch

    event = "fallback" if fallback else "deepgemm"
    if core_inputs is not None:
        event = "core_fallback"
    if torch.compiler.is_compiling() or event in _reported:
        return
    logger = logging.getLogger("vllm.hcu")
    if not logger.isEnabledFor(logging.INFO):
        return
    if query.is_cuda:
        with torch.cuda.device(query.device):
            if torch.cuda.is_current_stream_capturing():
                return
    with _report_lock:
        if event in _reported:
            return
        _reported.add(event)
    if core_inputs is not None:
        table, width = core_inputs
        if table.ndim == 2 and width > table.shape[1] * 64:
            fallback = f"score width {width} exceeds page64 table capacity {table.shape[1] * 64}"
        logger.info("HCU paged MQA DeepGEMM declined, keeping Core: %s", fallback)
    elif fallback:
        # The Triton provider can itself delegate to the generic Torch reader.
        logger.info("HCU paged MQA DeepGEMM fallback to vllm_paged_mqa_triton provider: %s", fallback)
    else:
        logger.info("HCU paged MQA executed deepgemm.fp8_fp4_paged_mqa_logits")


@lru_cache(maxsize=1)
def _provider():
    # This is a different interface from the legacy signed-input-unsafe
    # paged_mqa_logits. Never substitute the latter by name.
    try:
        from deepgemm import fp8_fp4_paged_mqa_logits as score
        from deepgemm import get_paged_mqa_logits_metadata as plan
    except ImportError:
        return None
    from hcu_adapter._base import Missing

    if any(isinstance(fn, Missing) or not callable(fn) for fn in (plan, score)):
        return None
    try:
        signature(plan).bind(None, 64, 1)
        abi = signature(score)
        if "is_prefill" not in abi.parameters:
            return None
        abi.bind(None, None, None, None, None, None, 64, is_prefill=False)
    except (TypeError, ValueError):
        return None
    return plan, score


def _supported(query, cache, weights, table, width):
    import torch

    rows = query.shape[0] * query.shape[1]
    return (
        query.is_cuda and torch.version.hip is not None
        and 0 < rows <= 65535 and query.shape[2] in (32, 64)
        and 0 < width <= table.shape[1] * 64 and width % 64 == 0
        and rows * width < 1 << 31
        and cache.stride(0) >= 8448 and cache.stride(0) % 16 == 0
        and cache.data_ptr() % 16 == 0 and query.data_ptr() % 16 == 0
        and not query.requires_grad and not weights.requires_grad
        and torch.cuda.get_device_properties(query.device).gcnArchName.split(":")[0]
        in ("gfx936", "gfx938")
    )


def try_decode(query, cache, weights, lengths, table, width, *, core_fallback=True):
    """Fixed-width non-MX decode. As in Core, only the causal prefix is valid."""
    import torch

    batch, steps, heads, dim = query.shape
    if (dim != 128 or query.dtype != torch.float8_e4m3fn
            or cache.shape[1:] != (64, 1, 132) or not cache.shape[0]
            or cache.dtype != torch.uint8 or cache.stride(-1) != 1 or cache.stride(1) != 132
            or weights.shape != (batch * steps, heads) or weights.dtype != torch.float32
            or lengths.numel() != batch * steps or lengths.dtype != torch.int32
            or table.ndim != 2 or table.shape[0] < batch or table.dtype != torch.int32
            or any(t.device != query.device for t in (cache, weights, lengths, table))
            or not _supported(query, cache, weights, table, width)):
        if core_fallback:
            _report_dispatch(query, "unsupported device, geometry or layout",
                             core_inputs=(table, width))
        return None
    provider = _provider()
    if provider is None:
        if core_fallback:
            _report_dispatch(query, "DTK scoring or metadata ABI unavailable",
                             core_inputs=(table, width))
        return None
    plan, score = provider
    with torch.cuda.device(query.device):
        original = lengths.reshape(batch, steps)
        safe = original.clamp(min=1, max=width).contiguous()
        # A speculative group shares a page table. Only a wholly padded
        # request may have its first page replaced with the safe page.
        live = original if steps == 1 else original.amax(dim=1, keepdim=True)
        pages = torch.where(live > 0, table[:batch, :width // 64], 0).contiguous()
        units = torch.cuda.get_device_properties(query.device).multi_processor_count
        schedule = plan(safe, 64, units)
        scores = score((query.contiguous(), None), cache, weights.contiguous(),
                       safe, pages, schedule, width, is_prefill=False)
        if (scores.shape != (batch * steps, width) or scores.device != query.device
                or scores.dtype != torch.float32 or scores.stride(-1) != 1):
            raise RuntimeError("unexpected DeepGEMM page64 MQA output")
    _report_dispatch(query)
    return scores


def fp32_paged_mqa_logits(q, cache, weights, lengths, table, metadata,
                          max_model_len, indices=None):
    from hcu_adapter.kernels import mla_attention_emu, vllm_paged_mqa_triton

    if q[1] is not None:
        raise NotImplementedError("HCU DeepGEMM paged MQA requires non-MX FP8")
    query = q[0]
    mla_attention_emu._validate_fp32_paged_mqa(query, cache, weights, lengths, table)
    scores = try_decode(query, cache, weights, lengths, table, max_model_len,
                        core_fallback=False)
    if scores is None:
        result = vllm_paged_mqa_triton.fp32_paged_mqa_logits(
            q, cache, weights, lengths, table, metadata, max_model_len, indices=indices,
        )
        _report_dispatch(query, "DTK scoring or metadata ABI unavailable"
                         if _supported(query, cache, weights, table, max_model_len)
                         else "unsupported device, geometry or layout")
        return result

    from hcu_adapter.kernels._paged_mqa_mask_triton import owned_logits_mask

    return owned_logits_mask(scores, lengths.contiguous())
