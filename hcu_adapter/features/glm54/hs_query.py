# SPDX-License-Identifier: Apache-2.0
import torch
import triton
import triton.language as tl
from .online_kv import rounded_rope

@triton.jit
def _fused(X,W,C,S,Y,P,B:tl.constexpr,K:tl.constexpr,M:tl.constexpr):
    h=tl.program_id(0)
    j=tl.program_id(1)
    row=tl.program_id(2)*M+tl.arange(0,M)
    col=j*B+tl.arange(0,B)
    src=X+(row[:,None]*64+h)*256
    acc=tl.full((M,B),0.,tl.float32)
    for t in tl.static_range(192//K):
        k=t*K+tl.arange(0,K)
        x=tl.load(src+k[None,:])
        w=tl.load(W+(h*192+k[:,None])*512+col[None,:])
        acc=tl.dot(x,w,acc)
    v=acc.to(tl.bfloat16)
    target=Y+(row[:,None]*64+h)*576
    tl.store(target+col[None,:],v)
    peak=tl.max(tl.abs(v.to(tl.float32)),1)
    if j==0:
        c=tl.arange(0,64)[None,:]
        r=rounded_rope(src+192,C,S,row[:,None],c,c<64)
        tl.store(target+512+c,r)
        peak=tl.maximum(peak,tl.max(tl.abs(r),1))
    tl.store(P+(row*64+h)*(512//B)+j,peak)

@triton.jit
def _fp8(X,Peak,Out,Scale,B:tl.constexpr,T:tl.constexpr):
    row=tl.program_id(1)
    i=tl.program_id(0)
    peak=tl.load(Peak+row*B+tl.arange(0,B))
    scale=tl.maximum(tl.max(peak,0),1.e-12)*(1./448.)
    if i==0:
        tl.store(Scale+row,scale)
    off=(row*64*576+i*T)+tl.arange(0,T)
    x=tl.load(X+off).to(tl.float32)
    v=tl.minimum(448.,tl.maximum(-448.,tl.div_rn(x,scale)))
    tl.store(Out+off,v.to(tl.float8e4nv))

def query(q,w,cs,b=128,k=64,m=32,nw=2,t=1024):
    tmp=q.new_empty(32,1,64,576)
    out=torch.empty_like(tmp,dtype=torch.float8_e4m3fn)
    peak=q.new_empty((32,64*512//b),dtype=torch.float32)
    scale=peak.new_empty(32)
    _fused[(64,512//b,32//m)](q,w,*cs,tmp,peak,b,k,m,num_warps=nw,matrix_instr_nonkdim=16,enable_fp_fusion=False)
    _fp8[(64*576//t,32)](tmp,peak,out,scale,64*512//b,t,num_warps=2,enable_fp_fusion=False)
    return out,scale
