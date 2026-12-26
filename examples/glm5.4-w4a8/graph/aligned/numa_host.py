# SPDX-License-Identifier: Apache-2.0
"""First-touch rank-private USERPTR history on the GPU's NUMA node."""

import ctypes
import json
import os
import re
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
import torch.distributed as dist
from hcu_vllm_das.parallel.minimax31_hisparse import loaded_hip_runtime


def gpu_numa_node(device_index):
    address = ctypes.create_string_buffer(32)
    fn = loaded_hip_runtime().hipDeviceGetPCIBusId
    fn.argtypes = (ctypes.c_char_p, ctypes.c_int, ctypes.c_int)
    fn.restype = ctypes.c_int
    status = fn(address, len(address), device_index)
    if status:
        raise RuntimeError(f"hipDeviceGetPCIBusId failed on device {device_index}: {status}")
    pci = address.value.decode().lower()
    node = int(Path(f"/sys/bus/pci/devices/{pci}/numa_node").read_text())
    if node < 0:
        raise RuntimeError(f"no NUMA node reported for {pci}")
    return pci, node


def node_cpus(node):
    text = Path(f"/sys/devices/system/node/node{node}/cpulist").read_text()
    cpus = set()
    for part in text.strip().split(","):
        first, sep, last = part.partition("-")
        cpus.update(range(int(first), int(last) + 1) if sep else [int(first)])
    return cpus


@contextmanager
def local_first_touch(device_index):
    pci, node = gpu_numa_node(device_index)
    previous = os.sched_getaffinity(0)
    local = node_cpus(node) & previous
    if not local:
        raise RuntimeError(f"the worker has no allowed CPU on GPU NUMA node {node}")
    os.sched_setaffinity(0, local)
    try:
        yield pci, node
    finally:
        os.sched_setaffinity(0, previous)


def record_history(runner, pci=None, node=None):
    start = runner.host.storage.data_ptr()
    end = start + runner.host.registered_bytes
    starts = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        lo, hi = (int(x, 16) for x in line.split()[0].split("-"))
        if lo < end and hi > start:
            starts.add(lo)
    counts = Counter()
    for line in Path("/proc/self/numa_maps").read_text().splitlines():
        if int(line.split()[0], 16) in starts:
            for name, pages in re.findall(r"\bN(\d+)=(\d+)", line):
                counts[int(name)] += int(pages)
    report = {
        "rank": runner.rank,
        "pci": pci,
        "gpu_node": node,
        "node_pages": dict(counts),
        "registered_bytes": runner.host.registered_bytes,
    }
    Path(f"host_numa.rank{runner.rank}.json").write_text(json.dumps(report, indent=2) + "\n")


@contextmanager
def coordinated_history(runner, *, pin=True):
    """Vote before allocation and again after affinity restoration and diagnostics."""
    device = runner.text.emb.device
    status = torch.ones(1, device=device, dtype=torch.int32)
    failure = None
    with ExitStack() as stack:
        try:
            if pin:
                pci, node = stack.enter_context(local_first_touch(device.index))
            else:
                pci, node = gpu_numa_node(device.index)
        except Exception as exc:
            failure = exc
            status.zero_()
        dist.all_reduce(status, op=dist.ReduceOp.MIN, group=runner.dp)
        if not status.item():
            # Every peer exits here, including those that must unbind.
            raise RuntimeError("NUMA preflight failed on at least one rank") from failure

        try:
            with stack.pop_all():
                yield
            record_history(runner, pci, node)
        except Exception as exc:
            failure = exc
            status.zero_()
    dist.all_reduce(status, op=dist.ReduceOp.MIN, group=runner.dp)
    if not status.item():
        raise RuntimeError("host history setup failed on at least one rank") from failure
