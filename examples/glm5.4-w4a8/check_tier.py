# SPDX-License-Identifier: Apache-2.0
"""Correctness checks only. Run with one available HCU."""
import torch
from hcu_vllm_das.parallel.glm54_tier import HostBank, StreamedBanks
from hcu_vllm_das.parallel.glm54_stream_attn import StreamAttention,tile_mask
torch.manual_seed(54)
def sample(*shape):return torch.randn(*shape,device='cuda').bfloat16()

def test_tier():
    rows=torch.randperm(513,device='cuda')
    data=sample(513,576)
    bank=HostBank(513,sample(16,576))
    bank.commit(rows,data)
    assert torch.equal(data,bank.read(rows))
    changed=sample(100,576)
    data[:100]=changed
    bank.commit(rows[:100],changed)
    subset=torch.randint(0,513,(190,),device='cuda')
    assert torch.equal(bank.read(rows[subset]),data[subset])
    tiers=StreamedBanks([sample(513,128) for _ in range(106)],set(range(20)))
    tiers.layers[0].commit(rows,data)
    got=torch.cat(list(tiers.tiles(0,rows.split(31))))
    assert torch.equal(got,data)
    from hcu_vllm_das.parallel.glm54_wire import encode, decode
    fp8=StreamedBanks([sample(513,128) for _ in range(106)],set(range(21)),True)
    packet=encode(data)
    fp8.layers[105].commit(rows,packet)
    got=torch.cat(list(fp8.tiles(105,rows.split(37))))
    assert torch.equal(got,packet) and torch.equal(decode(got),decode(packet))
    print("tier pass")

def test_attention():
    for m,n in ((1,257),(17,113),(112,333)):
        q=sample(m,64,256)
        pos=torch.arange(n-m,n,device='cuda')
        kv=sample(n,2,64,256)
        window=sample(131,2,64,256)
        selected=torch.rand(m,n,device='cuda').topk(55,dim=-1).indices
        acc=StreamAttention(q)
        for j in range(0,n,73):
            tile=kv[j:j+73]
            acc.update(tile,tile_mask(pos,j,len(tile),selected))
        acc.update(window,tile_mask(pos,n-131,131,sliding=True))
        got=acc.finish()
        k,v=torch.cat([kv,window]).unbind(1)
        score=torch.einsum("mhd,nhd->mhn",q.float(),k.float())/16
        mask=torch.zeros_like(score[:,0],dtype=torch.bool)
        mask.scatter_(1,selected,True)
        mask[:,:n]&=torch.arange(n,device='cuda')<=pos[:,None]
        delta=pos[:,None]-torch.arange(n-131,n,device='cuda')
        mask[:,n:]=(delta>=0)&(delta<128)
        prob=score.masked_fill(~mask[:,None,:],-torch.inf).softmax(-1)
        ref=torch.einsum("mhn,nhd->mhd",prob,v.float()).flatten(1).bfloat16()
        rel=(got.float()-ref.float()).norm()/ref.float().norm()
        print("attn",m,n,rel.item(),(got-ref).abs().max().item(),flush=True)
        assert rel<.001

if __name__=='__main__':
    test_tier()
    test_attention()
