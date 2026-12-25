# SPDX-License-Identifier: Apache-2.0
"""Exercise physical page addressing for all suffix sizes, without a model."""
import torch
from hcu_vllm_das.parallel.glm54_c4 import PART, PREFIX, Resident, Suffix


def check(rank, batch):
    order = torch.randperm(182272)
    segments = []
    for req in range(batch):
        cursor = PREFIX + req*16384
        for chunk in (rank,15-rank):
            length = (chunk+1)*PART
            table = torch.cat((order[:PREFIX],order[cursor:cursor+length]))
            offset = len(segments)*PART
            segments.append((slice(offset,offset+PART),table,len(table)-PART-127))
    plan = Suffix(segments, rank)
    for i,(sl,read,win) in enumerate(segments):
        assert torch.equal(read,plan.keys[i//2][:len(read)])
        ids = torch.arange(len(read))
        base,_ = plan.offsets[i]
        assert torch.equal(read,plan.main[torch.where(ids>=PREFIX,ids+base,ids)])
        expected = read[win:].unfold(0,128,1)
        assert torch.equal(expected,plan.windows[plan.win_ids[sl,0].long()])


if __name__ == "__main__":
    torch.manual_seed(54)
    for size in (1,2,3):
        for rank in range(8):
            check(rank,size)
    slab = torch.zeros((1024,320),dtype=torch.bfloat16)
    store = Resident(slab)
    ids = torch.randperm(len(slab))
    x = torch.randint(256,(len(slab),612),dtype=torch.uint8)
    store.commit(ids,x)
    assert torch.equal(store.read(ids),x)
    assert not slab.view(torch.uint8).flatten()[len(slab)*612:].any()
    print("PASS 24 suffix layouts, 96 physical segments and packed slot writes")
