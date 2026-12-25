# SPDX-License-Identifier: Apache-2.0
"""Verify per-query-tile column compaction against the uncompacted kernel."""
import torch
from hcu_vllm_das.parallel.glm54_stream_attn import StreamAttention

torch.manual_seed(105)
for m,n in ((1,4096),(61,115),(129,2049),(257,4096)):
    q=torch.randn((m,64,256),device="cuda",dtype=torch.bfloat16)
    got=StreamAttention(q)
    ref=StreamAttention(q)
    for prob in [0.,.003,.016,.35,1.]:
        mask=torch.rand((m,n),device="cuda")<prob
        if prob<1:
            mask[:m//2]=False
        kv=torch.randn((n,2,64,256),device="cuda",dtype=torch.bfloat16)
        got.update(kv,mask,sparse=True)
        ref.update(kv,mask,sparse=False)
    a,b=got.finish().float(),ref.finish().float()
    assert torch.isfinite(a).all()
    rel=(a-b).norm()/b.norm()
    print("compact",m,n,rel.item(),(a-b).abs().max().item())
    assert rel<.001
