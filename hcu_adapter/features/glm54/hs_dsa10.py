# SPDX-License-Identifier: Apache-2.0
"""gfx938 only. The packed format applies to the full lifetime of a target index page."""
import ctypes as ct
from pathlib import Path

import torch
import triton
import triton.language as tl

_lib = None


def install(runner):
    global _lib
    hs = runner.hs
    if not (runner.mtp and hs.radix and hs.wide and hs.fast and not hs.real
            and set(runner.widths) == {4, 8, 12, 16, 32} and runner.block == 16
            and runner.limit == 148480 and runner.capacity % 16 == 0
            and torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(':')[0] == 'gfx938'):
        raise RuntimeError("DSA10 requires gfx938 HiSparse BS64 MTP3, 16-token pages and N=148480")
    lib = ct.CDLL(str(Path(__file__).with_name("libhs_dsa10.so")))
    lib.launch.argtypes = [ct.c_void_p]*7 + [ct.c_int, ct.c_void_p]
    lib.update.argtypes = [ct.c_void_p]*6
    _lib = lib
    hs.dsa10 = True
    print(f"GLM54 DSA10 rank={runner.rank} block=16 target=packed widths=4,8,12,16,32", flush=True)


@triton.jit
def offset(ids, c):
    # [block, phase, quartet, token, half, element] = [B,4,4,16,2,4].
    return ((ids // 16) * 2048 + (ids % 16) * 8
            + (c // 32) * 512 + (c // 4 % 4) * 128 + (c // 16 % 2) * 4 + c % 4)


@triton.jit
def _write(P, K, Slots):
    row = tl.program_id(0)
    col = tl.arange(0, 128)
    slot = tl.load(Slots + row).to(tl.int64)
    tl.store(P + offset(slot, col), tl.load(K + row * 128 + col))


def update_score(q, page, weights, table, pos, out, owner, key, slots):
    m = len(q)
    if (m not in (4, 8, 12, 16, 32) or page.ndim != 2 or page.shape[1] != 128
            or len(page) % 16 or table.ndim != 2 or table.size(0) < m
            or table.size(1) < 9280 or table.stride(1) != 1
            or not 9280 <= table.stride(0) < 2**26):
        raise ValueError(f"Invalid packed DSA input: {page.shape}, {table.shape}, {table.stride()}")
    for t, dtype, shape in (
        (q, torch.bfloat16, (m,32,128)), (key, torch.bfloat16, (m,128)),
        (page, torch.bfloat16, page.shape), (weights, torch.float32, (m,32)),
        (owner, torch.long, (m,)), (slots, torch.long, (m,)), (pos, torch.long, (m,)),
        (out, torch.float32, (m,148480)), (table, torch.int32, table.shape),
    ):
        if (t.dtype != dtype or t.shape != shape or t.device != q.device
                or (t is not table and not t.is_contiguous()) or t.data_ptr() % 16):
            raise ValueError(f"Invalid DSA tensor {t.dtype} {t.shape} {t.stride()}, expected {dtype} {shape}")
    if m != 32:
        _write[(m,)](page, key, slots, num_warps=1)
        return
    stream = torch.cuda.current_stream().cuda_stream
    qp = torch.empty_like(q)
    code = _lib.update(*(a.data_ptr() for a in (q,key,slots,qp,page)), stream)
    if not code:
        code = _lib.launch(*(a.data_ptr() for a in (qp,page,weights,table,pos,out,owner)),
                           table.stride(0), stream)
    if code:
        raise RuntimeError(f"DSA10 HIP launch error {code}")
