# SPDX-License-Identifier: Apache-2.0
"""Fuse GLM index RoPE and the seven FP32 Walsh-Hadamard stages."""
import torch
import triton
import triton.language as tl


@triton.jit
def _transform(X, C, S, Out, row, HEADS: tl.constexpr):
    i = tl.arange(0, 128)
    p = i % 32
    base = X + row * 128
    a = tl.load(base + 2*p, i < 64, 0.).to(tl.float32)
    b = tl.load(base + 2*p + 1, i < 64, 0.).to(tl.float32)
    c = tl.load(C + (row // HEADS)*32 + p).to(tl.float32)
    s = tl.load(S + (row // HEADS)*32 + p).to(tl.float32)
    # Keep torch BF16 rounding after each multiply and add/subtract.
    left = (a * tl.where(i < 32, c, s)).to(tl.bfloat16).to(tl.float32)
    right = (b * tl.where(i < 32, s, c)).to(tl.bfloat16).to(tl.float32)
    rot = tl.where(i < 32, left-right, right+left).to(tl.bfloat16)
    x = tl.where(i < 64, rot, tl.load(base + i, i >= 64, 0.)).to(tl.float32)
    for k in tl.static_range(7):
        y = tl.gather(x, i ^ (1 << k), axis=0)
        x = tl.where((i & (1 << k)) == 0, x+y, y-x)
    tl.store(Out + row*128 + i, x * 0.08838834764831845)


@triton.jit
def _index_features(X, C, S, Out, HEADS: tl.constexpr):
    _transform(X, C, S, Out, tl.program_id(0), HEADS)


@triton.jit
def _pair(Q, K, C, S, Y, Z, M: tl.constexpr):
    row = tl.program_id(0)
    if row < M * 32:
        _transform(Q, C, S, Y, row, 32)
    else:
        _transform(K, C, S, Z, row - M * 32, 1)


def paired_features(q, k, cs):
    m = len(q)
    if (not q.is_cuda or q.shape != (m, 32, 128) or k.shape != (m, 1, 128)
            or any(t.shape != (m, 1, 32) for t in cs) or not m
            or any(t.device != q.device or t.dtype != torch.bfloat16 or not t.is_contiguous()
                   for t in (q, k, *cs))):
        return fused_features(q, cs), fused_features(k, cs)
    y, z = torch.empty_like(q), torch.empty_like(k)
    _pair[(m * 33,)](q, k, *cs, y, z, m, num_warps=1, enable_fp_fusion=False)
    return y, z


def fused_features(v, cs):
    if (v.ndim != 3 or v.shape[1:] not in ((1,128),(32,128)) or not v.is_cuda
            or v.dtype != torch.bfloat16 or not v.is_contiguous() or not len(v)
            or any(t.device != v.device or t.dtype != v.dtype or not t.is_contiguous()
                   or t.shape != (len(v),1,32) for t in cs)):
        from hcu_adapter.features.glm54.model import index_features
        return index_features(v, cs)
    out = torch.empty_like(v)
    _index_features[(len(v)*v.size(1),)](v,*cs,out,v.size(1),num_warps=1,enable_fp_fusion=False)
    return out
@triton.jit
def joint(Q,P,W,T,Pos,Y,Owners,STR:tl.constexpr,N:tl.constexpr,B:tl.constexpr,
          TILE:tl.constexpr,SW:tl.constexpr,PACK:tl.constexpr, GROUP:tl.constexpr=4,
          TRANSPOSE:tl.constexpr=False):
    row=(tl.program_id(0) if SW else tl.program_id(1))*GROUP
    start=(tl.program_id(1) if SW else tl.program_id(0))*TILE
    t=start+tl.arange(0,TILE)
    h=tl.arange(0,32)
    c=tl.arange(0,128)
    # Duplicate only the first lane for the 6-to-8 reduction padding.
    idx = tl.arange(0, 8 if GROUP == 6 else 4)
    r = row + tl.where(idx < GROUP, idx, 0)
    lanes=tl.load(Owners+r)
    positions=tl.load(Pos+r)
    end=tl.max(positions,0)
    if start>end:
        return
    if (tl.min(lanes,0)>=0)&(tl.min(lanes,0)==tl.max(lanes,0)):
        valid=(t<=end)&(t<N)
        block=tl.load(T+row*STR+t//B,valid,0)
        ids=block.to(tl.int64)*B+t%B
        k=tl.load(P+ids[:,None]*128+c[None,:],valid[:,None],0.)
        for g in tl.static_range(GROUP//PACK):
            a=row+g*PACK
            heads=tl.arange(0,32*PACK)
            q=tl.load(Q+(a*32+heads[:,None])*128+c[None,:])
            w=tl.load(W+a*32+heads)
            if TRANSPOSE:
                # Keep the 32-head reduction in the contiguous dimension.
                dots=tl.maximum(tl.dot(k,tl.trans(q)),0.)*w[None,:]
                z=tl.trans(tl.sum(tl.reshape(dots,(TILE,PACK,32)),2))
                rr=a+tl.arange(0,PACK)
                live=(t[None,:]<=tl.load(Pos+rr)[:,None])&(t[None,:]<N)
                tl.store(Y+rr[:,None]*N+t[None,:],z,live)
            else:
                score=tl.maximum(tl.dot(q,tl.trans(k)),0.)*w[:,None]
                if PACK==1:
                    live=(t<=tl.load(Pos+a))&(t<N)
                    tl.store(Y+a*N+t,tl.sum(score,0),live)
                else:
                    z=tl.sum(tl.reshape(score,(PACK,32,TILE)),1)
                    rr=a+tl.arange(0,PACK)
                    live=(t[None,:]<=tl.load(Pos+rr)[:,None])&(t[None,:]<N)
                    tl.store(Y+rr[:,None]*N+t[None,:],z,live)
    else:
        for a in range(row,row+GROUP):
            live=(t<=tl.load(Pos+a))&(t<N)
            block=tl.load(T+a*STR+t//B,live,0)
            ids=block.to(tl.int64)*B+t%B
            k=tl.load(P+ids[:,None]*128+c[None,:],live[:,None],0.)
            q=tl.load(Q+(a*32+h[:,None])*128+c[None,:])
            w=tl.load(W+a*32+h)
            logits=tl.maximum(tl.dot(q,tl.trans(k)),0.)
            tl.store(Y+a*N+t,tl.sum(logits*w[:,None],0),live)



def paired_history(a, qr, cs, pos, layer, index_cache, slot, *, selector, project):
    """NativeDP graph always writes and returns the current page, including padding."""
    from torch.nn import functional as F
    key = F.layer_norm(project(a, layer["wk"]).float(), (128,),
                       layer["ln_w"], layer["ln_b"], 1.e-6).bfloat16()[:, None]
    query = project(qr, layer["wq"]).view(-1, 32, 128)
    q, k = paired_features(query, key, cs)
    keys = index_cache(slot, k.squeeze(1))
    if keys is None:
        return None
    weights = F.linear(a.float(), layer["weights"]) * (32 ** -0.5)
    return selector(q, keys, weights, pos)
