# SPDX-License-Identifier: Apache-2.0
"""HCU test for GLM54 CT kernels. Compare only valid rows, including skew."""
import statistics
import torch
import triton
from hcu_adapter.kernels.w4a8_int8_triton import _channel_int4_int8_kernel
from hcu_vllm_das.parallel.glm54_ct import masked_mm


def reference(q, s, w, ws, counts):
    e, m, k = q.shape
    n = w.size(1)
    out = torch.empty((e, m, n), device=q.device, dtype=torch.bfloat16)
    _channel_int4_int8_kernel[(e, triton.cdiv(m, 16), n // 64)](
        q, s, w, ws, out, counts, m, n, k, 16, 64, 128,
        num_warps=4, enable_fp_fusion=False)
    return out


def bench(fn, args):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(8)]
    events[0].record()
    for event in events[1:]:
        fn(*args)
        event.record()
    torch.cuda.synchronize()
    return statistics.median(a.elapsed_time(b) for a, b in zip(events, events[1:]))


def check(m, n, k):
    dev = "cuda"
    q = torch.randint(-128, 128, (32, m, k), device=dev, dtype=torch.int8)
    s = torch.rand((32, m), device=dev)
    w = torch.randint(0, 256, (32, n, k // 2), device=dev, dtype=torch.uint8)
    ws = torch.rand((32, n, 1), device=dev, dtype=torch.bfloat16)
    c = torch.bincount(torch.randint(0, 32, (m,), device=dev), minlength=32).int()
    if m == 33:
        c.zero_()
        c[31] = m
    args = q, s, w, ws, c
    rows = torch.arange(m, device=dev)[None, :] < c[:, None]
    ref = reference(*args)[rows]
    test = masked_mm(*args)[rows]
    torch.testing.assert_close(test, ref, rtol=0, atol=0)
    a, b = bench(reference, args), bench(masked_mm, args)
    print(f"M={m} N={n} K={k} equal=True median_ms={a:.4f}/{b:.4f} speedup={a/b:.2f}", flush=True)


if __name__ == "__main__":
    torch.manual_seed(760)
    for cap in (1, 8, 18, 33, 247, 949, 1024):
        for dims in ((4096, 6144), (6144, 2048)):
            check(cap, *dims)
