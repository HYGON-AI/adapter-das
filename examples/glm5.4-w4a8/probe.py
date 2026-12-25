# SPDX-License-Identifier: Apache-2.0
"""Eight-rank eager integration probe using the same adapter as the service."""
import os
from datetime import timedelta
import torch
import torch.distributed as dist
from hcu_adapter.features.glm54.model import LoopText, TOP_K
from tokenizers import Tokenizer


@torch.inference_mode()
def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(2)
    dist.init_process_group("nccl", timeout=timedelta(minutes=25))
    ep = dist.new_group(list(range(8)), backend="nccl")
    root = os.environ["MODEL"]
    tokenizer = Tokenizer.from_file(root + "/tokenizer.json")
    engine = LoopText(root, dist.group.WORLD, ep)
    engine.read()
    for prompt in ("中国的首都是", "1+1="):
        state = {}
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        output = []
        def cache(slot, kv):
            state[slot] = kv if slot not in state else torch.cat([state[slot], kv])
            return [state[slot-28], state[slot]] if 54 <= slot < 82 else [state[slot]]
        start = 0
        for _ in range(8):
            end = start + len(ids)
            assert end <= TOP_K
            hidden = engine(engine.emb[torch.tensor(ids, device="cuda")],
                            torch.arange(start, end, device="cuda"), cache)
            scores = engine.logits(hidden[-1:])
            assert torch.isfinite(scores).all()
            tok = int(scores.argmax())
            output.append(tok)
            if rank == 0:
                print("generation", repr(prompt), output, repr(tokenizer.decode(output)), flush=True)
            if tok in (154820, 154827, 154829):
                break
            start, ids = end, [tok]
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
