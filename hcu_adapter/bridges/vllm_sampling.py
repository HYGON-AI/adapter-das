# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Reserve space for speculative sampling before extensible KV warmup."""

import logging

from hcu_adapter.infra.kill_switch import op_disabled

LOG = logging.getLogger(__name__)


def _sort_chunk_limit(vocab):
    from vllm.v1.sample.ops import topk_topp_sampler

    if (topk_topp_sampler.HAS_TRITON
            and topk_topp_sampler.topk_topp_triton.is_supported(vocab)):
        return 0
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import get_max_chunk_logits

    return get_max_chunk_logits(vocab)


def reserve_sampling_workspace(worker):
    """Budget Core's own PyTorch sort even when custom kernels are disabled."""
    cache = worker.cache_config
    if (not getattr(cache, "enable_extensible_kv_cache", False)
            or cache.kv_cache_memory_bytes is not None
            or op_disabled("vllm_sampling")):
        return
    drafts = getattr(worker.vllm_config, "num_scheduled_spec_tokens", 0)
    if not drafts:
        return
    runner = worker.model_runner
    if not runner.is_last_pp_rank or runner.is_pooling_model:
        return
    vocab = runner.vocab_size
    # Core profiles one sampled row per request. Verification can process
    # all draft positions plus the bonus token in one top-k/top-p call.
    rows = min(runner.max_num_reqs * (drafts + 1), runner.max_num_tokens,
               _sort_chunk_limit(vocab))
    # DTK's large FP32 sort peaked at 32 bytes per entry (values, int64
    # indices and scratch). Also budget the input and the FP32 working copy.
    # Keep Core's chunk boundaries: splitting the sort changes top-p masks.
    required = rows * vocab * (32 + 4 + 4)
    profiled = getattr(worker, "peak_activation_memory", 0)
    if required > profiled:
        LOG.info("Reserving %d bytes for speculative sampling (%d rows, %d vocabulary, "
                 "profiled %d bytes)", required, rows, vocab, profiled)
        worker.peak_activation_memory = required
