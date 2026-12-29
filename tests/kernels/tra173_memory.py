# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Output lifetime check shared by the compressor GPU test and lane verifier."""


def measure_output_memory(torch, gemm, x, weight):
    """Measure one warmed call. Split-K scratch is gone at the live snapshot."""
    cuda = torch.cuda
    cuda.synchronize()
    before = cuda.memory_stats()
    out = gemm(x, weight)
    cuda.synchronize()
    live = cuda.memory_stats()
    assert out.shape == (x.shape[0], weight.shape[0])
    assert out.dtype == torch.float32
    out_bytes = out.numel() * out.element_size()
    storage_bytes = out.untyped_storage().nbytes()
    del out
    cuda.synchronize()
    released = cuda.memory_stats()

    # Use current counters only. Allocator rounding and unsplit blocks can
    # increase allocated bytes without changing requested bytes or count.
    allocated = "allocated_bytes.all.current"
    requested = "requested_bytes.all.current"
    count = "allocation.all.current"
    padding = live[allocated] - before[allocated] - out_bytes
    requested_extra = live[requested] - before[requested] - out_bytes
    count_extra = live[count] - before[count] - 1
    persistent = released[allocated] - before[allocated]
    persistent_requested = released[requested] - before[requested]
    persistent_count = released[count] - before[count]
    return {
        "out_bytes": out_bytes,
        "storage_bytes": storage_bytes,
        "allocated_padding_bytes": padding,
        "requested_extra_bytes": requested_extra,
        "alloc_count_extra": count_extra,
        "persistent_delta_bytes": persistent,
        "persistent_requested_bytes": persistent_requested,
        "persistent_count": persistent_count,
        "memory_ok": (
            storage_bytes == out_bytes
            and requested_extra == count_extra == 0
            and persistent == persistent_requested == persistent_count == 0
        ),
    }
