"""MTP3, N aligned to 64, FP32 scores. Write masked values in place of a prefill."""
import triton
import triton.language as tl

@triton.jit
def scan(Q,P,W,T,Pos,Y,Owners,STR:tl.constexpr,N:tl.constexpr,B:tl.constexpr,
         SW:tl.constexpr,SMALL:tl.constexpr):
    row=(tl.program_id(0) if SW else tl.program_id(1))*4
    t=(tl.program_id(1) if SW else tl.program_id(0))*64+tl.arange(0,64)
    rr=row+tl.arange(0,4)
    lanes=tl.load(Owners+rr)
    pos=tl.load(Pos+rr)
    end=tl.max(pos,0)
    c=tl.arange(0,128)
    if tl.min(t,0)>end:
        tl.store(Y+rr[:,None]*N+t[None,:],tl.full((4,64),-float('inf'),tl.float32))
        return
    if (tl.min(lanes,0)>=0)&(tl.min(lanes,0)==tl.max(lanes,0)):
        valid=t<=end
        block=tl.load(T+row*STR+t//B,valid,0)
        if SMALL:
            ids=block.to(tl.int32)*B+t%B
        else:
            ids=block.to(tl.int64)*B+t%B
        k=tl.load(P+ids[:,None]*128+c[None,:],valid[:,None],0.)
        heads=tl.arange(0,128)
        q=tl.load(Q+(row*32+heads[:,None])*128+c[None,:])
        w=tl.load(W+row*32+heads)
        dots=tl.maximum(tl.dot(k,tl.trans(q)),0.)*w[None,:]
        z=tl.trans(tl.sum(tl.reshape(dots,(64,4,32)),2))
        tl.store(Y+rr[:,None]*N+t[None,:],tl.where(t[None,:]<=pos[:,None],z,-float('inf')))
    else:
        h=tl.arange(0,32)
        for a in range(row,row+4):
            live=t<=tl.load(Pos+a)
            block=tl.load(T+a*STR+t//B,live,0)
            ids=block.to(tl.int64)*B+t%B
            k=tl.load(P+ids[:,None]*128+c[None,:],live[:,None],0.)
            q=tl.load(Q+(a*32+h[:,None])*128+c[None,:])
            w=tl.load(W+a*32+h)
            logits=tl.maximum(tl.dot(q,tl.trans(k)),0.)
            tl.store(Y+a*N+t,tl.where(live,tl.sum(logits*w[:,None],0),-float('inf')))
