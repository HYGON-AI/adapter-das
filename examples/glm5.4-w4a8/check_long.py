# SPDX-License-Identifier: Apache-2.0
import torch
from hcu_vllm_das.parallel.glm54_wire import encode, decode
from hcu_vllm_das.parallel.glm54_lt import project, solution, PREFERRED
from hcu_vllm_das.parallel.glm54_ops import quant
from lightop.gemmopt import mqa_logits
from lightop.fuse_topk_transform import topk_transform_ragged_v2

torch.manual_seed(54)
def rand(*shape):
    return torch.randn(*shape,device="cuda").bfloat16()

x=rand(8192,576)
x[0]=0
x[:,512:]*=100
packet=encode(x)
out=decode(packet)
assert torch.equal(out[0],x[0])
for a,b in zip(x.split((512,64),1),out.split((512,64),1)):
    rel=(a.float()-b.float()).norm()/a.float().norm()
    print('wire',packet.size(1),rel.item())
    assert rel<.03

for m in (1,95,128,1024,1064,8192):
    for n,k in PREFERRED:
        x=rand(m,k)
        w=torch.randint(-127,128,(n,k),device='cuda',dtype=torch.int8)
        c=torch.rand((n,1),device='cuda')
        q,r=quant(x)
        actual=project(x,(w,c))
        pad=max(32,(m+15)//16*16)-m
        ref=(torch._int_mm(torch.nn.functional.pad(q,(0,0,0,pad)),w.t())[:m].float()*r[:,None]*c.t()).bfloat16()
        rel=(actual.float()-ref.float()).norm()/ref.float().norm()
        print('lt',m,n,k,solution(x.device,1 if m==1 else 128 if m<=128 else 1024,n,k),rel.item())
        assert rel<.001
        del actual,ref

for n in (2049,8192,65536,147456):
    m=17
    q=rand(m,32,128)
    w=torch.randn(m,32,device='cuda')
    k=rand(n,128)
    end=torch.arange(n-m+1,n+1,device='cuda',dtype=torch.int32)
    zero=torch.zeros_like(end)
    score=mqa_logits(q,k,w,zero,end)
    assert score.shape==(m,n)
    gold=score.topk(2048,dim=1).indices
    assert (gold<end[:,None]).all() or n-m+1<2048
    if n-m+1>=2048:
        out=torch.empty((m,2048),device='cuda',dtype=torch.int32)
        topk_transform_ragged_v2(score,end,out_offsets=zero,out_indices=out)
        assert (out<end[:,None]).all() and (out>=0).all()
        assert torch.equal(score.gather(1,gold),score.gather(1,out.long()).sort(descending=True).values)
    ref=(q[:1].float()@k.float().T).relu_()
    ref=torch.bmm(w[:1,None],ref).squeeze(1)
    print('mqa',n,(score[:1,:n-m+1]-ref[:,:n-m+1]).abs().max().item())
    torch.testing.assert_close(score[:1,:n-m+1],ref[:,:n-m+1],atol=.003,rtol=.001)
