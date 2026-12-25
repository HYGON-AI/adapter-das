# SPDX-License-Identifier: Apache-2.0
"""Compare three physically prepacked expert slots against the original CT kernel."""
from hcu_adapter.features.glm54 import model
from hcu_vllm_das.parallel.glm54_hipc import ct_quant, run_received
from hcu_vllm_das.parallel.glm54_ops import experts
from pathlib import Path
from contextlib import ExitStack
import os,torch
torch.manual_seed(54)
row=model.static_layout()[0][:33]
with ExitStack() as stack:
 r=model.Reader(Path(os.environ["MODEL"]),stack,0)
 key="model.language_model.layers.3.mlp.experts"
 packed=r.experts(key,3)
 print('real shape',[(list(t.shape),str(t.dtype),t.is_contiguous()) for t in packed])
 x=torch.randn(33,6144,device='cuda').bfloat16()
 ids=torch.arange(33,device='cuda')[:,None].expand(-1,8).contiguous()
 w=torch.full((33,8),.125,device='cuda')
 # Exercise each slot once instead of duplicating a route.
 ids=(ids+torch.arange(8,device='cuda'))%33
 w.zero_(); w[:,0]=1
 q,s=ct_quant(x)
 y=run_received((q[0],s[0]),ids,w,[8]*33,packed)
 assert torch.isfinite(y).all()
 for slot in [0,16,32]:
  k=key+'.'+str(row[slot])+'.'
  def weight(p):
   return r.cpu(k+p+'.weight_packed').view(torch.uint8),r.cpu(k+p+'.weight_scale')
  a,sa=weight('gate_proj');b,sb=weight('up_proj');d,sd=weight('down_proj')
  ct=tuple(t.cuda()[None].expand(32,-1,-1).contiguous() for t in [torch.cat((a,b)),d,torch.cat((sa,sb)),sd])
  ref=experts(x[slot:slot+1],torch.arange(8,device='cuda')[None],torch.tensor([[1.,0,0,0,0,0,0,0]],device='cuda'),ct,0)
  assert torch.equal(y[slot],ref[0].bfloat16()), (slot,(y[slot]!=ref[0]).sum().item(),(y[slot]-ref[0]).abs().max().item())
  print('matched',slot,row[slot])
 print('REAL PASS')
