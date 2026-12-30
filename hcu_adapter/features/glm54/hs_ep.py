# SPDX-License-Identifier: Apache-2.0
"""HIP IPC packets and sparse FP32 returns with graph-safe RCCL rendezvous.

The plugin's exchange_barrier can trap when a peer is delayed. Payloads
still go directly to the destination IPC arena. Only a single int32 is
reduced between writes and reads. ABI 1 reserves 256 bytes for flags.
"""
import torch
import torch.distributed as dist
import triton
import triton.language as tl

from .ep_ipc_bench import HIDDEN, PACKET, RANKS, IpcTransport


@triton.jit
def _read_packets(Peers, Rank, Out, N: tl.constexpr, WORDS: tl.constexpr):
    base = tl.load(Peers + Rank).to(tl.pointer_type(tl.int32))
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    src = base + 64 + 8 * N * 6144
    tl.store(Out + i, tl.load(src + i, i < WORDS, 0), i < WORDS)


@triton.jit
def _return(Down, Words, Weights, Rows, Peers, Rank, N: tl.constexpr):
    token = tl.program_id(0)
    col = tl.program_id(1) * 256 + tl.arange(0, 256)
    start = token * 1553 + 1537
    total = tl.full((256,), 0, tl.float32)
    active = 0
    for j in tl.static_range(8):
        expert = tl.load(Words + start + j) - Rank * 33
        if (expert >= 0) & (expert < 33):
            offset = tl.load(Rows + token * 8 + j)
            x = tl.load(Down + (expert * (((N * 8 + 127) // 128) * 128) + offset) * 6144 + col)
            total += x.to(tl.float32) * tl.load(Weights + start + 8 + j)
            active = 1
    if active != 0:
        dst = tl.load(Peers + token // N).to(tl.pointer_type(tl.float32))
        tl.store(dst + 64 + (Rank * N + token % N) * 6144 + col, total)


@triton.jit
def _combine(Words, Peers, Rank, Shared, Out, N: tl.constexpr):
    token = tl.program_id(0)
    col = tl.program_id(1) * 256 + tl.arange(0, 256)
    start = (Rank * N + token) * 1553 + 1537
    sources = 0
    for j in tl.static_range(8):
        e = tl.load(Words + start + j)
        sources = sources | tl.where(e >= 0, 1 << (tl.maximum(0, e) // 33), 0)
    base = tl.load(Peers + Rank).to(tl.pointer_type(tl.float32))
    total = tl.full((256,), 0, tl.float32)
    for j in tl.static_range(8):
        src = (1, 3, 2, 4, 6, 5, 7, 0)[j]
        if (sources & (1 << src)) != 0:
            total += tl.load(base + 64 + (src * N + token) * 6144 + col)
    out = token * 6144 + col
    tl.store(Out + out, total + tl.load(Shared + out).to(tl.float32))


class WideArena:
    """Same IPC ABI as the native packets, using a Triton send for non-native widths."""
    def __init__(self, width=32):
        self.width = width

    def bs64_ipc_rows(self):
        return self.width

    def bs64_ipc_bytes(self):
        return 256 + RANKS * self.width * (4 * HIDDEN + PACKET)


@triton.jit
def _send_wide(Data, Peers, Rank, N: tl.constexpr, WORDS: tl.constexpr):
    dst = tl.load(Peers + tl.program_id(1)).to(tl.pointer_type(tl.int32))
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    val = tl.load(Data + i, i < WORDS, 0)
    tl.store(dst + 64 + 8 * N * 6144 + Rank * WORDS + i, val, i < WORDS)


class SparseIPC(IpcTransport):
    """The next packet rendezvous also protects the previous return reads."""
    def __init__(self, lib, group, width):
        if (width not in (4, 6, 8, 12, 16, 24, 32, 48, 64) or lib.bs64_ipc_rows() != width or
                lib.bs64_ipc_bytes() != 256 + RANKS * width * (4 * HIDDEN + PACKET)):
            raise ValueError("Unexpected GLM IPC arena layout")
        super().__init__(lib, group, width)
        self.signal = torch.zeros(1, device=self.peers.device, dtype=torch.int32)
        if type(self) is SparseIPC:
            print(f"GLM54 HiSparse IPC rank={self.rank} rows={width} fence=rccl-int32", flush=True)

    def packet(self, data, send):
        if send and isinstance(self.lib, WideArena):
            if (data.shape != (self.rows, PACKET) or data.dtype != torch.uint8
                    or not data.is_contiguous() or data.device != self.peers.device):
                raise ValueError("Invalid wide IPC send buffer")
            words = data.numel() // 4
            return _send_wide[(triton.cdiv(words, 256), RANKS)](
                data.view(torch.int32), self.peers, self.rank, self.rows, words)
        if send:
            return super().packet(data, True)
        if (data.shape != (self.rows * RANKS, PACKET) or data.dtype != torch.uint8
                or not data.is_contiguous() or data.device != self.peers.device):
            raise ValueError("Invalid IPC receive buffer")
        dist.all_reduce(self.signal, group=self.group)
        words = data.numel() // 4
        _read_packets[(triton.cdiv(words, 256),)](
            self.peers, self.rank, data.view(torch.int32), self.rows, words)

    def merge(self, down, packets, rows, shared, *, shared_stream=None):
        n = self.rows
        if (down.shape != (33, ((n * 8 + 127) // 128) * 128, HIDDEN) or down.dtype != torch.bfloat16
                or packets.shape != (n * RANKS, PACKET // 4) or packets.dtype != torch.int32
                or rows.shape != (n * RANKS, 8) or rows.dtype != torch.int32
                or shared.shape != (n, HIDDEN) or shared.dtype != torch.bfloat16
                or not all(t.device == self.peers.device and t.is_contiguous()
                           for t in (down, packets, rows, shared))):
            raise ValueError("Unexpected IPC combine layout")
        _return[(n * RANKS, HIDDEN // 256)](
            down, packets, packets.view(torch.float32), rows, self.peers, self.rank, n)
        dist.all_reduce(self.signal, group=self.group)
        if shared_stream is not None:
            root = torch.cuda.current_stream()
            root.wait_stream(shared_stream)
            if not torch.cuda.is_current_stream_capturing():
                shared.record_stream(root)
        out = torch.empty_like(shared)
        _combine[(n, HIDDEN // 256)](packets, self.peers, self.rank, shared, out, n)
        return out
