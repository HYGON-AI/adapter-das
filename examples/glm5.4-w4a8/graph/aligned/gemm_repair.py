# SPDX-License-Identifier: Apache-2.0
"""Exact M=8 epilogue repair and narrow screening of bandwidth candidates."""

import triton
import triton.language as tl
from lightop.minimax31_decode_lt import _library
from lightop.minimax31_decode_lt import project as lt_project


@triton.jit
def finish_split(
    U, R, C, Y, N: tl.constexpr, PARTS: tl.constexpr, BLOCK: tl.constexpr, PRODUCT_FIRST: tl.constexpr
):
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = tl.program_id(1)
    acc = tl.full((BLOCK,), 0, tl.int32)
    for p in tl.static_range(PARTS):
        acc += tl.load(U + (p * 8 + row) * N + col, col < N, 0)
    r = tl.load(R + row)
    c = tl.load(C + col, col < N, 0.0)
    if PRODUCT_FIRST:
        y = acc.to(tl.float32) * (r * c)
    else:
        y = (acc.to(tl.float32) * r) * c
    tl.store(Y + row * N + col, y, col < N)


def native_plans(q, r, w, c):
    lib = _library(None)
    plan = lib.create_plan(w.size(0), q.size(0), q.size(1), c.data_ptr(), r.data_ptr(), 0)
    if not plan:
        return []
    try:
        return sorted(
            {
                lib.solution_id(plan, i)
                for i in range(lib.plan_count(plan))
                if lib.solution_workspace(plan, i) == 0
            }
        )
    finally:
        lib.destroy_plan(plan)


def lt(q, r, w, c, solution):
    return lt_project(None, w, c.flatten(), q, r, solution)
