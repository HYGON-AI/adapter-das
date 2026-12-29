# SPDX-License-Identifier: Apache-2.0
"""First-touch rank-private USERPTR history on the GPU's NUMA node."""

import ctypes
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
    print(f"GLM54 host NUMA {report}", flush=True)


@contextmanager
def coordinated_history(runner, *, pin=True):
    """Vote before allocation and again after affinity restoration and diagnostics."""
    device = runner.text.emb.device
    from vllm.distributed.parallel_state import get_dp_group
    # No RCCL kernel should be in flight while a peer is mapping host pages.
    torch.cuda.synchronize(device)
    group = get_dp_group().cpu_group
    status = torch.ones(1, device="cpu", dtype=torch.int32)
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
        dist.all_reduce(status, op=dist.ReduceOp.MIN, group=group)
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
    dist.all_reduce(status, op=dist.ReduceOp.MIN, group=group)
    if not status.item():
        raise RuntimeError("host history setup failed on at least one rank") from failure
    print(f"GLM54 host sync complete rank={runner.rank}", flush=True)

def lock_history(runner):
    """Keep this worker's private USERPTR pages resident until mmap teardown."""
    host = runner.host
    size = host.registered_bytes
    if size != host.storage.numel() or host.storage.element_size() != 1:
        raise ValueError("Expected a contiguous byte backing for GLM54 history")
    if not host.storage.is_contiguous() or host.storage.data_ptr() % 4096 or size % 4096:
        raise ValueError("HiSparse history must occupy complete pages")
    # Do not modify a global memory policy or lock any other allocation.
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mlock.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    libc.mlock.restype = ctypes.c_int
    if libc.mlock(host.storage.data_ptr(), size):
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    print(f"GLM54 locked history rank={runner.rank} bytes={size}", flush=True)


class HipHistory:
    """One independent, mapped HIP host allocation, retained by all tensor views."""

    def __init__(self, shape):
        import math
        import weakref

        if len(shape) != 4 or any(type(n) is not int or n <= 0 for n in shape):
            raise ValueError("expected positive layers, owners, stride and bytes")
        size = math.prod(shape)
        if math.prod(shape[1:]) % 4096 or size > (1 << 63) - 1:
            raise ValueError("HIP history needs page-aligned layers")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("allocate mapped history outside graph capture")
        runtime = loaded_hip_runtime()
        pointer = ctypes.c_void_p
        ref = ctypes.POINTER(pointer)
        alloc = runtime.hipHostMalloc
        alloc.argtypes = (ref, ctypes.c_size_t, ctypes.c_uint)
        alloc.restype = ctypes.c_int
        free = runtime.hipHostFree
        free.argtypes = (pointer,)
        free.restype = ctypes.c_int
        resolve = runtime.hipHostGetDevicePointer
        resolve.argtypes = (ref, pointer, ctypes.c_uint)
        resolve.restype = ctypes.c_int
        host, device = pointer(), pointer()
        status = alloc(ctypes.byref(host), size, 0x2)  # hipHostMallocMapped
        if status or not host.value:
            raise RuntimeError(f"hipHostMallocMapped failed, bytes={size} status={status}")
        try:
            status = resolve(ctypes.byref(device), host, 0)
            if status or not device.value:
                raise RuntimeError(f"hipHostGetDevicePointer failed, status={status}")
            backing = (ctypes.c_uint8 * size).from_address(host.value)
        except BaseException:
            free(host)
            raise
        # torch.frombuffer holds the buffer through the last storage reference.
        # Avoid HIP calls after runtime teardown during interpreter shutdown.
        self._release = weakref.finalize(backing, free, host)
        self._release.atexit = False
        self.storage = torch.frombuffer(backing, dtype=torch.uint8, count=size).view(shape)
        ctypes.memset(host, 0, size)
        self.registered_bytes = size
        self.device_ptr = device.value
