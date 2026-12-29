# SPDX-License-Identifier: Apache-2.0
"""Long-history Decode. The HIP kernels use the same stream as the parent graph."""
import ctypes as ct
from pathlib import Path

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from .hs_ep import SparseIPC, _read_packets

here = Path(__file__).parent
read_lib = ct.CDLL(str(here / "libhsread.so"))
read_lib.hs_read.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 12
ipc_lib = ct.CDLL(str(here / "libfence.so"))
ipc_lib.gate.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p]


def read(store, frame, slot, bank, selected, output, join):
    args = (store.pointers[bank:bank+1], store.tail[bank], store.hot[bank],
            frame.owner, frame.first, store.side, selected, frame.matches[id(selected)],
            output, store.swa[slot - 54] if join else None, frame.read)
    if (frame.owner.dtype != torch.long or selected.dtype != torch.long or
            frame.read.dtype != torch.long or frame.first.dtype != torch.bool or
            store.side.dtype != torch.int32 or args[7].dtype != torch.int32 or
            any(not t.is_contiguous() for t in args if t is not None)):
        raise ValueError("Invalid layout for HIP HiSparse gather")
    rc = read_lib.hs_read(8, 256, join, len(selected),
                          *(t.data_ptr() if t is not None else None for t in args),
                          torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"HIP gather error {rc}")


# A singleton sends the original BF16 expert output and applies its FP32
# routing weight on the owner. Multi-expert partial sums stay FP32.
@triton.jit
def compact_return(Down,Words,W,Rows,Peers,Rank,T:tl.constexpr):
    token = tl.program_id(0)
    col = tl.program_id(1)*T+tl.arange(0,T)
    start=token*1553+1537
    ids=tl.arange(0,8)
    ee=tl.load(Words+start+ids)-Rank*33
    valid=(ee>=0)&(ee<33)
    cnt=tl.sum(valid.to(tl.int32),0)
    if cnt==0:
        return
    dst = tl.load(Peers + token // 32)
    out = 64+(Rank*32+token%32)*6144
    if cnt==1:
        e=tl.sum(tl.where(valid,ee,0),0)
        j=tl.sum(tl.where(valid,ids,0),0)
        row=tl.load(Rows+token*8+j)
        x=tl.load(Down+(e*256+row)*6144+col)
        tl.store(dst.to(tl.pointer_type(tl.bfloat16))+out*2+col,x)
    else:
        total=tl.full((T,),0,tl.float32)
        for j in tl.static_range(8):
            e=tl.load(Words+start+j)-Rank*33
            if (e>=0)&(e<33):
                row=tl.load(Rows+token*8+j)
                x=tl.load(Down+(e*256+row)*6144+col)
                total+=x.to(tl.float32)*tl.load(W+start+8+j)
        tl.store(dst.to(tl.pointer_type(tl.float32))+out+col,total)

@triton.jit
def compact_combine(Words,W,Peers,Rank,Shared,Out,T:tl.constexpr):
    token=tl.program_id(0)
    col=tl.program_id(1)*T+tl.arange(0,T)
    start=(Rank*32+token)*1553+1537
    base=tl.load(Peers+Rank)
    total=tl.full((T,),0,tl.float32)
    mask=0
    multi=0
    for i in tl.static_range(8):
        e=tl.load(Words+start+i)
        b=tl.where(e>=0,1<<(tl.maximum(0,e)//33),0)
        multi=multi|(mask&b)
        mask=mask|b
    for a in tl.static_range(8):
        src=(1,3,2,4,6,5,7,0)[a]
        off=64+(src*32+token)*6144
        if (mask&(1<<src))!=0:
            if (multi&(1<<src))!=0:
                total+=tl.load(base.to(tl.pointer_type(tl.float32))+off+col)
            else:
                idx=0
                for j in tl.static_range(8):
                    e=tl.load(Words+start+j)
                    idx=tl.where((e>=src*33)&(e<src*33+33),j,idx)
                v=tl.load(base.to(tl.pointer_type(tl.bfloat16))+off*2+col)
                total+=v.to(tl.float32)*tl.load(W+start+8+idx)
    dest=token*6144+col
    tl.store(Out+dest,total+tl.load(Shared+dest).to(tl.float32))


class Mailbox(SparseIPC):
    def __init__(self, lib, group, width):
        if width != 32:
            raise ValueError("Compact exchange requires 32 rows")
        super().__init__(lib, group, width)
        if self.arena.data_ptr() != self.ptr:
            raise RuntimeError("Mismatched IPC allocation")
        self.seq = torch.zeros(2, device=self.peers.device, dtype=torch.int32)
        self.arena.view(torch.uint8).flatten()[:256].zero_()
        dist.barrier(group=group, device_ids=[torch.cuda.current_device()])
        print(f"GLM54 HiSparse IPC rank={self.rank} rows=32 fence=ipc-seq compact=1024", flush=True)

    def gate(self, phase):
        rc = ipc_lib.gate(self.peers.data_ptr(), self.rank, phase, self.seq.data_ptr(),
                          torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"HIP IPC rendezvous error {rc}")

    def packet(self, data, send):
        if send:
            return super().packet(data, True)
        if (data.shape != (256, 6212) or data.dtype != torch.uint8 or
                not data.is_contiguous() or data.device != self.peers.device):
            raise ValueError("Invalid receive buffer")
        self.gate(0)
        words = data.numel() // 4
        _read_packets[(triton.cdiv(words, 256),)](
            self.peers, self.rank, data.view(torch.int32), 32, words)

    def merge(self, down, packets, rows, shared, *, shared_stream=None):
        if (down.shape != (33, 256, 6144) or down.dtype != torch.bfloat16 or
                packets.shape != (256, 1553) or packets.dtype != torch.int32 or
                rows.shape != (256, 8) or rows.dtype != torch.int32 or
                shared.shape != (32, 6144) or shared.dtype != torch.bfloat16 or
                not all(t.device == self.peers.device and t.is_contiguous()
                        for t in (down, packets, rows, shared))):
            raise ValueError("Unexpected compact IPC combine layout")
        weights = packets.view(torch.float32)
        compact_return[(256, 6)](down, packets, weights, rows, self.peers,
                                 self.rank, 1024, num_warps=2)
        self.gate(1)
        if shared_stream is not None:
            root = torch.cuda.current_stream()
            root.wait_stream(shared_stream)
            if not torch.cuda.is_current_stream_capturing():
                shared.record_stream(root)
        out = torch.empty_like(shared)
        compact_combine[(32, 24)](packets, weights, self.peers, self.rank, shared,
                                   out, 256, enable_fp_fusion=False, num_warps=2)
        return out
