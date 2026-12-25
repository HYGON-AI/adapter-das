# SPDX-License-Identifier: Apache-2.0
"""Fixed-owner DP8 replay. Global scheduler rows are packed in rank order."""
import torch
import torch.nn.functional as F
from hcu_vllm_das.parallel.glm54_decode import history, flashmla
from hcu_vllm_das.parallel.minimax31_hisparse import MappedHostStorage
import torch.distributed as dist
from .model import rotary
from .phase import PhaseRunner, ops


class BatchDecode(PhaseRunner):
    def __init__(self, text):
        super().__init__(text, [], 1)
        if not self.flashmla or self.kv_scale != 1 or not self.expert or hasattr(text, "dflash"):
            raise ValueError("requires static GLM FP8 scale 1 without speculation")
        self.fast_step = True
        self.capture_draft = False

    def allocate(self, batch, prefix, steps):
        if min(batch, steps) < 1 or prefix < 2048 or prefix + steps > 1048576:
            raise ValueError("unsupported history extent")
        self.phase = ops.Phase(self.dp, False, batch, self.rank)
        self.phase.decode = True
        self.prefix, self.steps = prefix, steps
        m = self.phase.width
        self.main, self.tail, self.swa, self.keys = {}, {}, {}, {}
        self.device = self.text.emb.device
        # USERPTR preserves each rank's independent history without the
        # power-of-two rounding of separate torch pinned allocations.
        stride = (prefix + 63) // 64 * 64
        layer_bytes = m * stride * 576
        self.host = None
        status = torch.ones(1, device=self.device, dtype=torch.int32)
        failure = None
        try:
            self.host = MappedHostStorage((78, m, stride, 576), layer_bytes=layer_bytes,
                                          zero=True, zero_threads=2)
            assert self.host.registered_bytes == 78 * layer_bytes
        except Exception as exc:
            failure = exc
            status.zero_()
        dist.all_reduce(status, op=dist.ReduceOp.MIN, group=self.dp)
        if not status.item():
            raise RuntimeError("USERPTR registration failed on at least one rank") from failure
        print(f"rank={self.rank} USERPTR {self.host.registered_bytes} bytes", flush=True)
        # Historical second-pass rows require only a 128-entry sliding window.
        for slot in range(106):
            if 54 <= slot < 82:
                self.swa[slot] = torch.zeros(m, 128, 576, device=self.device, dtype=torch.uint8)
                continue
            layer = self.layers[slot if slot < 54 else slot - 28]
            self.main[slot] = self.host.storage[len(self.main)]
            self.tail[slot] = torch.empty(m, steps, 576, dtype=torch.uint8, device=self.device)
            if "index" in layer:
                self.keys[slot] = torch.zeros(m, prefix + steps, 128, dtype=torch.bfloat16, device=self.device)
        self.reset()

    def reset(self):
        self.step = 0
        for win in self.swa.values():
            win.zero_()
        # The tail is overwritten before it becomes visible in either cache.

    def index_cache(self, slot, key):
        keys = self.keys[slot]
        if isinstance(self.step, torch.Tensor):
            keys.index_copy_(1, self.position, key[:, None])
        else:
            keys[:, self.prefix + self.step].copy_(key)
        return keys

    def select(self, q, keys, w, pos):
        self.nidx += 1
        return history.select(q, keys, w, self.prefix + self.step + 1)

    def attention(self, qr, kv, cs, pos, layer, slot, selected):
        latent = F.rms_norm(kv[:, :512], (512,), layer["knorm"], 1.e-5)
        value = torch.cat((latent, rotary(kv[:, None, 512:], *cs).squeeze(1)), -1)
        torch._assert_async(value.abs().amax() <= 448, "KV outside E4M3")
        row = value.to(torch.float8_e4m3fn).view(torch.uint8)
        second = 54 <= slot < 82
        bank = slot - 28 if second else slot
        if isinstance(self.step, torch.Tensor):
            if second:
                self.swa[slot].index_copy_(1, self.ring, row[:, None])
            else:
                self.tail[slot].index_copy_(1, self.step, row[:, None])
        elif second:
            self.swa[slot][:, self.step % 128].copy_(row)
        else:
            self.tail[slot][:, self.step].copy_(row)
        q = self.project(qr, layer["qb"]).view(-1, 64, 256)
        q = torch.cat((q[..., :192], rotary(q[..., 192:], *cs)), -1)
        visible = history.read(self.main[bank], self.tail[bank], selected, self.step + 1, self.prefix)
        if second:
            # FP8 rows already include RoPE. Keep chronological order for reproducibility.
            window = (self.swa[slot].index_select(1, self.window_order)
                      if isinstance(self.step, torch.Tensor)
                      else self.swa[slot].roll(-1 - self.step, 1))
            visible = torch.cat((visible, window), 1)
            self.nwin += 1
        y = flashmla.independent(q, layer["absorbed_kb"], visible)
        self.nmla += 1
        return self.project(y, layer["out"])

    def advance(self, ids):
        if ids.shape != (self.phase.size,):
            raise ValueError("incorrect request state")
        self.nidx = self.nmla = self.nwin = 0
        if isinstance(self.step, torch.Tensor):
            torch._assert_async((self.step < self.steps).all(), "past last step")
            self.position = self.step + self.prefix
            self.ring = self.step % 128
            self.window_order = (self.ring + 1 + torch.arange(128, device=ids.device)) % 128
            pos = self.position.expand(self.phase.width)
        else:
            if self.step >= self.steps:
                raise ValueError("past last step")
            pos = ids.new_full((self.phase.width,), self.prefix + self.step)
        x = self.text.emb[self.phase.shard(ids)]
        out = self.text(x, pos, None, self.index_cache, phase=self)
        if (self.nidx, self.nmla, self.nwin) != (len(self.keys), 106, 28):
            raise RuntimeError("incomplete decode coverage")
        logits = self.text.logits(self.phase.collect(out))
        torch._assert_async(torch.isfinite(logits).all(), "invalid logits")
        self.step += 1
        return logits.argmax(-1)
