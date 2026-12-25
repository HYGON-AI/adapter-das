# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""torch-native DSA top-k functions for sgl_kernel stub (HCU).

sglang's DSA indexer defaults to the sgl-kernel topk backend; only
fast_topk_transform_fused / fast_topk_transform_ragged_fused /
fast_topk_v2 are missing on the HIP build. These torch equivalents keep the
same contract (values in [-inf-masked windows]; -1 padding for short rows;
paged transform gathers the page_size=1 table).
"""

from functools import wraps

import torch

# Set once by the fixed HIP bridge, after plugin ownership is resolved.
_ordered = False


def _topk_local_indices(score, lengths, topk, row_starts=None):
    """Per-row top-k of the [row_start, row_start+length) window.

    Returns int32 [B, topk] indices local to the window start, -1 padded.
    """
    batch, width = score.shape
    out = score.new_full((batch, topk), -1, dtype=torch.int32)
    if batch == 0 or topk == 0 or width == 0:
        return out
    if row_starts is None:
        row_starts = torch.zeros_like(lengths)
    row_starts = row_starts.to(dtype=torch.int32, device=score.device)
    lengths = lengths.to(dtype=torch.int32, device=score.device)

    cols = torch.arange(width, dtype=torch.int32, device=score.device).unsqueeze(0)
    valid = (cols >= row_starts.unsqueeze(1)) & (
        cols < (row_starts + lengths).unsqueeze(1)
    )
    masked = score.masked_fill(~valid, float("-inf"))
    k = min(topk, width)
    if _ordered:
        # Stable selection breaks equal scores by column. Sort only the
        # selected columns before translating to the caller's address space.
        idx = torch.argsort(masked, descending=True, stable=True)[:, :k]
        valid_idx = masked.gather(1, idx) != float("-inf")
        idx = idx.masked_fill(~valid_idx, width).sort(dim=1).values
        local = idx.to(torch.int32) - row_starts.unsqueeze(1)
        out[:, :k] = local.masked_fill(idx == width, -1)
        return out
    values, idx = torch.topk(masked, k, dim=-1)
    local = idx.to(torch.int32) - row_starts.unsqueeze(1)
    local = local.masked_fill(values == float("-inf"), -1)
    out[:, :k] = local
    return out


def fast_topk_transform_fused(
    score,
    lengths,
    page_table_size_1,
    cu_seqlens_q=None,
    topk=2048,
    row_starts=None,
):
    """Top-k + page-table transform (page_size=1 table gather)."""
    local = _topk_local_indices(score, lengths, topk, row_starts)
    safe = local.clamp(min=0).long()
    table = page_table_size_1.to(torch.int32)
    if table.numel() == 0:
        return torch.full_like(local, -1)
    # A request can have zero queries even when requests == query rows.
    # An already expanded table instead has one row per query.
    if cu_seqlens_q is not None and table.shape[0] == cu_seqlens_q.numel() - 1:
        # Map packed queries without duplicating a full page table per token.
        rows = torch.arange(score.shape[0], device=score.device, dtype=cu_seqlens_q.dtype)
        table_rows = torch.searchsorted(cu_seqlens_q[1:], rows, right=True)
        valid = (local >= 0) & (local < table.shape[1]) & (table_rows[:, None] < table.shape[0])
        gathered = table[table_rows.clamp_max(table.shape[0] - 1)[:, None],
                         safe.clamp_max(table.shape[1] - 1)]
        return torch.where(valid, gathered, -1)
    gathered = table.gather(1, safe)
    return torch.where(local < 0, local.new_full(local.shape, -1), gathered)


def fast_topk_transform_ragged_fused(score, lengths, topk_indices_offset, topk=2048, row_starts=None):
    """Top-k + ragged-KV base offset transform (extend path)."""
    local = _topk_local_indices(score, lengths, topk, row_starts)
    offset = topk_indices_offset.to(torch.int32).reshape(-1, 1)
    return torch.where(
        local < 0, local.new_full(local.shape, -1), local + offset
    )


def fast_topk_v2(score, lengths, topk, row_starts=None):
    """Plain top-k returning local-column indices int32 [B, topk]."""
    return _topk_local_indices(score, lengths, topk, row_starts)


def fast_topk_transform_fused_ragged(*args, **kwargs):  # legacy alias safety
    return fast_topk_transform_ragged_fused(*args, **kwargs)


def install():
    import sgl_kernel

    sgl_kernel.fast_topk_transform_fused = fast_topk_transform_fused
    sgl_kernel.fast_topk_transform_ragged_fused = fast_topk_transform_ragged_fused
    sgl_kernel.fast_topk_v2 = fast_topk_v2


def install_ordered_short_kpool():
    global _ordered
    if torch.version.hip is None:
        return

    from hcu_adapter.infra.glm53_launch import hcu_plugin_active

    if hcu_plugin_active():
        return

    # 替代档: 直接替换 KPool 调用方在函数内导入的 JIT 入口。
    from sglang.kernels.ops.attention.dsa import kpool_topk_transform
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.dsa import dsa_indexer_kpool, kpool_fp8_index

    from hcu_adapter.features.glm53_determinism import kpool_indexer, kpool_topk
    from hcu_adapter.infra import registry

    IndexerKPool = dsa_indexer_kpool.IndexerKPool
    original = IndexerKPool._full_topk_for_short_sequence
    if getattr(original, "_hcu_ordered_short_kpool", False):
        return

    @wraps(original)
    def ordered_short_topk(self, metadata, device):
        if envs.SGLANG_DSA_FUSE_TOPK.get() and not getattr(metadata, "force_unfused_topk", False):
            return original(self, metadata, device)

        # This path skips logits because every logical token fits in the
        # selection budget. Match the native selector's sequence order.
        lengths = metadata.get_seqlens_expanded()
        columns = torch.arange(
            self.index_topk + self.index_kpool - 1, dtype=torch.int32, device=device
        )
        valid = (columns < self.index_topk) & (columns < lengths[:, None])
        return torch.where(valid, columns, -1)

    ordered_short_topk._hcu_ordered_short_kpool = True
    # kpool_fp8_index imports this exact symbol inside the transform on each
    # call, even when SGLANG_DSA_FUSE_TOPK disables physical address mapping.
    ordered = kpool_topk.fast_kpool_topk_transform_fused
    with registry.registration_transaction():
        registry.register(
            "dsa_short_topk", ordered_short_topk,
            target=f"{IndexerKPool.__module__}:IndexerKPool._full_topk_for_short_sequence",
            mechanism=registry.MECH_SEAM,
            detail="Emit the complete short kpool context in logical token order on HIP",
        )
        registry.register(
            "dsa_kpool_topk", ordered,
            target=f"{kpool_topk_transform.__name__}:fast_kpool_topk_transform_fused",
            mechanism=registry.MECH_REBIND,
            detail="Select KPool groups by unique score/position keys and emit logical order",
        )
        kpool_indexer.install(dsa_indexer_kpool)
    IndexerKPool._full_topk_for_short_sequence = ordered_short_topk
    kpool_topk_transform.fast_kpool_topk_transform_fused = ordered
    # A CUDA-compatibility probe can enable the v2 fast path ahead of
    # this transform. Limit the opt-out to ordered KPool, never global Top-K.
    kpool_fp8_index._kpool_topk_v2_enabled = lambda: False
    _ordered = True
