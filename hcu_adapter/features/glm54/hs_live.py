"""Persistent count-aware SwiGLU + W4A8 quantizer for the fixed Decode layout."""
import torch,triton
import triton.language as tl
from triton.language.extra import libdevice
@triton.jit
def _apply(X,Q,S,row):
    col=tl.arange(0,2048)
    gate=tl.load(X+row*4096+col).to(tl.float32)
    up=tl.load(X+row*4096+2048+col).to(tl.float32)
    x=(gate*tl.sigmoid(gate)*up).to(tl.bfloat16).to(tl.float32)
    peak=tl.max(tl.abs(x),0)
    step=tl.div_rn(peak,127.5).to(tl.bfloat16).to(tl.float32)
    step=tl.where(step==0,0.0078125,step)
    codes=tl.div_rn(x,step).to(tl.bfloat16).to(tl.float32)
    codes=tl.maximum(-128.,tl.minimum(127.,codes))
    tl.store(Q+row*2048+col,libdevice.rint(codes).to(tl.int8))
    tl.store(S+row,step)

@triton.jit
def _rows(X,Q,S,C,P:tl.constexpr,CAP:tl.constexpr):
    i=tl.program_id(0)
    e=i%33
    n=tl.load(C+e)
    for j in range(i//33,n,P):
        _apply(X,Q,S,e*CAP+j)

@triton.jit
def _flat(X,Q,S,C,P:tl.constexpr,CAP:tl.constexpr):
    i=tl.program_id(0)
    e=tl.arange(0,64)
    n=tl.load(C+e,e<33,0)
    end=tl.cumsum(n,0)
    for j in range(i,tl.sum(n,0),P):
        row=tl.sum(tl.where((j>=end-n)&(j<end),e*CAP+j-end+n,0),0)
        _apply(X,Q,S,row)

def quant(x,c,p=512,w=2,flat=True):
    cap=x.size(1)
    assert cap in (128,256,384,512) and x.shape==(33,cap,4096) and x.is_contiguous() and x.dtype==torch.bfloat16 and c.shape==(33,) and c.is_contiguous()
    q=x.new_empty((33,cap,2048),dtype=torch.int8)
    s=x.new_empty((33,cap),dtype=torch.float32)
    if flat:_flat[(p,)](x,q,s,c,p,cap,num_warps=w,enable_fp_fusion=False)
    else:_rows[(p*33,)](x,q,s,c,p,cap,num_warps=w,enable_fp_fusion=False)
    return q,s
