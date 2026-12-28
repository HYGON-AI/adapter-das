# SPDX-License-Identifier: Apache-2.0
"""HIP IPC expert returns. Each worker owns its mappings for the graph lifetime."""

import ctypes as ct

import torch
import torch.distributed as dist

RANKS = 8
HIDDEN = 6144
PACKET = 6212


class IpcTransport:
    def __init__(self, lib, group, width):
        from deepgemm import mega

        if dist.get_world_size(group) != RANKS:
            raise ValueError("expected one eight-rank EP group")
        self.rank = dist.get_rank(group)
        self.group = group
        self.native = mega._C
        self.lib = lib
        self.rows = width
        self.ptr = self.arena = self.peers = None
        self.opened = [0] * RANKS
        handle = error = None
        try:
            self.arena, self.ptr, handle = self.native.allocate_hip_ipc_buffer(lib.bs64_ipc_bytes())
        except Exception as exc:  # noqa: BLE001 - all workers must join the status exchange
            error = exc

        handles = [None] * RANKS
        dist.all_gather_object(handles, handle, group)
        if None in handles:
            self._free()
            raise RuntimeError("HIP IPC allocation failed on a worker") from error

        try:
            # The native bulk opener cannot return partial progress on failure.
            # Open one peer at a time so rollback owns every acquired mapping.
            for i, peer in enumerate(handles):
                if i != self.rank:
                    self.opened[i] = self.native.open_hip_ipc_handles([handle, peer], 0)[1]
            addresses = self.opened.copy()
            addresses[self.rank] = self.ptr
            self.peers = torch.tensor(addresses, dtype=torch.int64, device=self.arena.device)
            torch.cuda.synchronize()
        except Exception as exc:  # noqa: BLE001 - all workers must join the status exchange
            error = exc
        ready = [None] * RANKS
        dist.all_gather_object(ready, error is None, group)
        if not all(ready):
            self.close()
            raise RuntimeError("HIP IPC mapping failed on a worker") from error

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

    def _free(self):
        if self.ptr is not None:
            self.native.free_hip_ipc_buffer(self.ptr)
            self.ptr = self.arena = self.peers = None

    def close(self):
        if self.ptr is None:
            return
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        self.native.close_hip_ipc_handles(self.opened)
        self.opened = [0] * RANKS
        dist.barrier(group=self.group)
        self._free()
