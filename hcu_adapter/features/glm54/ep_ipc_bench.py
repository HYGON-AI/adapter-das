# SPDX-License-Identifier: Apache-2.0
"""HIP IPC expert returns. Each worker owns its mappings for the graph lifetime."""

import ctypes as ct
from pathlib import Path

import torch
import torch.distributed as dist

RANKS = 8
HIDDEN = 6144
PACKET = 6212


class IpcTransport:
    def __init__(self, path, group, width):
        from deepgemm import mega

        if dist.get_world_size(group) != RANKS:
            raise ValueError("expected one eight-rank EP group")
        self.rank = dist.get_rank(group)
        self.group = group
        self.native = mega._C
        self.lib = ct.CDLL(str(Path(path).resolve()))
        self.lib.bs64_ipc_rows.restype = ct.c_int
        self.rows = self.lib.bs64_ipc_rows()
        if self.rows != width or width not in (4, 8, 12, 16):
            raise ValueError("wrong HIP IPC library for online Decode")
        self.lib.bs64_ipc_bytes.restype = ct.c_int
        self.arena, self.ptr, handle = self.native.allocate_hip_ipc_buffer(self.lib.bs64_ipc_bytes())
        handles = [None] * RANKS
        dist.all_gather_object(handles, handle, group)
        self.opened = self.native.open_hip_ipc_handles(handles, self.rank)
        addresses = self.opened.copy()
        addresses[self.rank] = self.ptr
        self.peers = torch.tensor(addresses, dtype=torch.int64, device=self.arena.device)

        torch.cuda.synchronize()
        dist.barrier(group=group)

    def packet(self, data, send):
        kernel = self.lib.send_packets if send else self.lib.collect_packets
        count = self.rows if send else self.rows * RANKS
        if (data.dtype != torch.uint8 or data.device != self.peers.device
                or data.shape != (count, PACKET) or not data.is_contiguous()
                or data.data_ptr() % 16):
            raise ValueError("invalid EP packet")
        if kernel.argtypes is None:
            kernel.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p]
            kernel.restype = ct.c_int
        err = kernel(data.data_ptr(), self.peers.data_ptr(), self.rank,
                     torch.cuda.current_stream().cuda_stream)
        if err:
            raise RuntimeError(f"HIP IPC packet exchange failed ({err})")

    def merge(self, down, packets, rows, shared):
        capacity = (self.rows * RANKS + 127) // 128 * 128
        if (
            down.shape != (33, capacity, HIDDEN)
            or packets.shape != (self.rows * RANKS, PACKET // 4)
            or rows.shape != (self.rows * RANKS, 8)
            or shared.shape != (self.rows, HIDDEN)
            or down.dtype != torch.bfloat16
            or shared.dtype != torch.bfloat16
            or packets.dtype != torch.int32
            or rows.dtype != torch.int32
        ):
            raise ValueError("unexpected compact EP merge layout")
        kernel = self.lib.bs64_ipc_sparse_combine
        if kernel.argtypes is None:
            kernel.argtypes = [ct.c_void_p] * 6 + [ct.c_int, ct.c_void_p]
            kernel.restype = ct.c_int
        output = torch.empty_like(shared)
        tensors = (down, packets, rows, shared, output)
        if not all(t.device == self.peers.device and t.is_contiguous() for t in tensors):
            raise ValueError("expected contiguous rank-local merge buffers")
        stream = torch.cuda.current_stream().cuda_stream
        error = kernel(*(t.data_ptr() for t in tensors), self.peers.data_ptr(), self.rank, stream)
        if error:
            raise RuntimeError(f"HIP IPC merge launch failed ({error})")
        return output

    def close(self):
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        self.native.close_hip_ipc_handles(self.opened)
        dist.barrier(group=self.group)
        self.native.free_hip_ipc_buffer(self.ptr)
