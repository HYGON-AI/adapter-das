# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""DTK 26.10 HIP Graph host ``[heap]`` leak regression guard.

A captured graph with multi-stream fork-join branches (``stream.wait_stream``)
produces parallel accumulate-dispatch graph nodes (``hipGraphNodeType == 200``).
On DTK 26.10 (``libgalaxyhip.so.5.2.26365.2328-0599bcb4``) every
``hipGraphLaunch`` under ``HIP_GRAPH_ACCUMULATE_DISPATCH=1`` and
``HIP_GRAPH_USE_CMD_CACHE=0`` permanently leaks native host heap inside
libgalaxyhip.so.5: synchronizing after each replay and even destroying the
graph exec do not reclaim it. Either disabling accumulate dispatch
(``ACCUMULATE_DISPATCH=0``) or enabling the command cache (``USE_CMD_CACHE=1``)
removes the leak completely.

Each case runs in a fresh interpreter because the DTK runtime reads the two
switches once at process start. The buggy combination is a strict xfail
watchpoint: it fails while the platform leak exists, and XPASS (red) alerts us
the day DTK fixes it so the marker can be removed. The two safe combinations
are asserted green and guard against regressions in the adapter controls.
"""

import json
import os
import subprocess
import sys

import pytest

BLOCKS = 64
STEPS = 200
WARMUP = 10
LEAK_LIMIT_KIB = 8 * 1024


def _require_hip_gpu():
    try:
        import torch
    except ImportError:
        pytest.skip("requires torch")
    if not torch.cuda.is_available() or getattr(torch.version, "hip", None) is None:
        pytest.skip("requires HCU/HIP device")


_CHILD = r"""
import json
import sys

import torch

blocks, steps, warmup = (int(value) for value in sys.argv[1:4])
assert torch.cuda.is_available(), "no HIP device in child"


def heap_dirty_kib():
    total = 0
    in_heap = False
    with open("/proc/self/smaps", encoding="utf-8") as stream:
        for line in stream:
            if line.rstrip().endswith("[heap]"):
                in_heap = True
            elif in_heap and line.startswith("Private_Dirty:"):
                total += int(line.split()[1])
                in_heap = False
    return total


main_stream = torch.cuda.Stream()
aux_stream = torch.cuda.Stream()
x = torch.zeros(64, device="cuda", dtype=torch.float32)
y = torch.zeros(64, device="cuda", dtype=torch.float32)


def body():
    for _ in range(blocks):
        aux_stream.wait_stream(main_stream)
        with torch.cuda.stream(aux_stream):
            y.add_(1.0)
        x.add_(1.0)
        main_stream.wait_stream(aux_stream)


with torch.cuda.stream(main_stream):
    body()
torch.cuda.synchronize()

graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph, stream=main_stream):
    body()
torch.cuda.synchronize()

for _ in range(warmup):
    graph.replay()
    torch.cuda.synchronize()

before = heap_dirty_kib()
for _ in range(steps):
    graph.replay()
    torch.cuda.synchronize()
after = heap_dirty_kib()
print(json.dumps({"heap_delta_kib": after - before}))
"""


def _heap_delta_kib(accumulate_dispatch, use_cmd_cache):
    environment = dict(
        os.environ,
        HCU_ADAPTER_HOST="none",
        HIP_GRAPH_ACCUMULATE_DISPATCH=str(accumulate_dispatch),
        HIP_GRAPH_USE_CMD_CACHE=str(use_cmd_cache),
        PYTHONUNBUFFERED="1",
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", _CHILD, str(BLOCKS), str(STEPS), str(WARMUP)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, (
        f"repro child failed rc={result.returncode}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    records = [line for line in result.stdout.splitlines() if line.startswith("{")]
    assert records, f"no JSON result from repro child:\n{result.stdout}\n{result.stderr}"
    return json.loads(records[-1])["heap_delta_kib"]


@pytest.mark.xfail(
    strict=True,
    reason="DTK 26.10 libgalaxyhip.so.5 permanently leaks host [heap] on every "
           "hipGraphLaunch for parallel type-200 nodes when "
           "HIP_GRAPH_ACCUMULATE_DISPATCH=1 and HIP_GRAPH_USE_CMD_CACHE=0; "
           "strict: XPASS alerts us when DTK fixes the runtime",
)
def test_accumulate_dispatch_without_cmd_cache_leaks_host_heap():
    _require_hip_gpu()
    delta = _heap_delta_kib(accumulate_dispatch=1, use_cmd_cache=0)
    assert delta < LEAK_LIMIT_KIB, (
        f"host [heap] grew by {delta} KiB over {STEPS} replays of "
        f"{BLOCKS} fork-join blocks (limit {LEAK_LIMIT_KIB} KiB); "
        "the DTK 26.10 graph-launch leak is still present"
    )


@pytest.mark.parametrize(
    ("accumulate_dispatch", "use_cmd_cache"),
    [(0, 0), (1, 1)],
    ids=["accumulate-dispatch-disabled", "cmd-cache-enabled"],
)
def test_safe_dispatch_combinations_do_not_leak_host_heap(
    accumulate_dispatch, use_cmd_cache
):
    _require_hip_gpu()
    delta = _heap_delta_kib(accumulate_dispatch, use_cmd_cache)
    assert delta < LEAK_LIMIT_KIB, (
        f"host [heap] grew by {delta} KiB with "
        f"HIP_GRAPH_ACCUMULATE_DISPATCH={accumulate_dispatch} "
        f"HIP_GRAPH_USE_CMD_CACHE={use_cmd_cache}"
    )
