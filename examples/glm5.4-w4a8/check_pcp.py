# SPDX-License-Identifier: Apache-2.0
"""Correctness only. No service, benchmark, or checkpoint read."""
import os,tempfile,datetime,json,sys
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from hcu_vllm_das.parallel.glm54_placement import load,physical,tables
from hcu_vllm_das.parallel import glm54_hipc as ep
from hcu_vllm_das.parallel import glm54_ops as ops


def work(rank,path,manifest):
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    torch.manual_seed(321)
    dist.init_process_group('nccl',init_method='file://'+path,rank=rank,world_size=8,
                            timeout=datetime.timedelta(seconds=180))
    layout=load(manifest)
    e=len(layout[0])//8
    # Same physical expert function for each slot, so every valid logical
    # Top8 route with weight 1/8 has the same independent CT oracle.
    def make(n,k):
        w=torch.randint(0,256,(1,n,k//2),dtype=torch.uint8,device='cuda')
        s=(torch.rand(1,n,1,device='cuda')*.003).bfloat16()
        return w.expand(e,-1,-1).contiguous(),s.expand(e,-1,-1).contiguous()
    w1,s1=make(4096,6144)
    w2,s2=make(6144,2048)
    packed=ep.prepack((w1,w2,s1,s2))
    print('packed',rank,packed[0].shape,packed[1].shape,flush=True)
    for m in (1,33,257):
        h=torch.randn(m,6144,device='cuda').bfloat16()
        ids=torch.arange(m*8,device='cuda').view(m,8)%e
        weights=torch.full((m,8),.125,device='cuda')
        q,s=ep.ct_quant(h)
        got=ep.run_received((q[0],s[0]),ids,weights,torch.bincount(ids.flatten(),minlength=e).tolist(),packed)
        ref=ops.experts(h,ids%32,weights,(w1[:32],w2[:32],s1[:32],s2[:32]),0)
        assert torch.equal(ref.bfloat16(),got),(m,(ref.bfloat16()!=got).sum().item())
    engine=ep.NormalEP(dist.group.WORLD,layout,'cuda',lambda x,p,**kw:torch.zeros_like(x))
    for m in (1,112,128):
        torch.manual_seed(81+rank+m)
        h=torch.randn(m,6144,device='cuda').bfloat16()
        router=torch.zeros(256,6144,device='cuda')
        bias=torch.rand(256,device='cuda')
        p=torch.arange(m,device='cuda',dtype=torch.long)
        ids=(bias+.5).topk(8).indices[None].expand(m,-1)
        dst=physical(ids,p,3,engine.maps[3])
        assert torch.equal(torch.tensor(layout[0],device='cuda')[dst],ids)
        layer=dict(layer_id=3,packed=packed,bias=bias,router=router,gate_up=None,down=None)
        real=0 if m==1 and rank else m
        y=engine(h,layer,p,real)
        ref=ops.experts(h,torch.arange(8,device='cuda')[None].expand(m,-1),
                        torch.full((m,8),2.5/8,device='cuda'),(w1[:32],w2[:32],s1[:32],s2[:32]),0)
        ref[real:]=0
        assert torch.isfinite(y).all()
        err=(y.float()-ref).norm()/ref.norm().clamp_min(1e-8)
        assert err<.01,(rank,m,err)
        print(json.dumps(dict(rank=rank,rows=m,rel_error=err.item())),flush=True)
    dist.barrier()
    dist.destroy_process_group()

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as td:
        mp.spawn(work,args=(td+'/store',sys.argv[1]),nprocs=8)
    print('ALL PASS',flush=True)
