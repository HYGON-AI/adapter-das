# SPDX-License-Identifier: Apache-2.0
"""Translate per-query causal positions into independently paged full/SWA banks."""
import torch


def request_rows(starts, slots):
    # Right insertion skips zero-length requests. Padding is mapped to row
    # zero for lookup. The masked store skips these slots entirely.
    rows = torch.arange(len(slots), dtype=starts.dtype, device=slots.device)
    return torch.searchsorted(starts[1:].contiguous(), rows, right=True).masked_fill(slots < 0, 0)


def page_ids(table, block, logical):
    safe = logical.clamp_min(0)
    physical = table.gather(1, safe // block)
    return (physical.long() * block + safe % block).masked_fill(logical < 0, -1)


def causal(positions, width):
    seq = torch.arange(width, device=positions.device)
    past = positions[:, None]
    return seq.expand(len(past), -1).masked_fill(seq > past, -1)


def window_ids(table, block, positions, columns):
    # FlashMLA receives the valid length separately. For very short histories
    # repeat the last valid row instead of touching a future block.
    timeline = (positions[:, None] + 1 - len(columns)).clamp_min(0) + columns
    return page_ids(table, block, timeline.clamp_max(positions[:, None]))


def gather_rows(bank, rows):
    # Never read an unallocated tail block, even for masked queries.
    return bank.index_select(0, rows.clamp_min(0).flatten()).view(*rows.shape, -1)
