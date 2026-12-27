# SPDX-License-Identifier: Apache-2.0
"""BS64 replay candidates. Serving and the editable packages are left untouched."""

from functools import partial

import torch
import torch.nn.functional as F
from hcu_adapter.features.glm54.batch_decode import BatchDecode
from hcu_adapter.features.glm54.model import HIDDEN, index_features, index_query
from hcu_vllm_das.parallel import glm54_ops

from gemm_repair import lt, native_plans


class OptimizedReplay(BatchDecode):
    def __init__(self, text):
        super().__init__(text)
        self.features = frozenset()
        self.packed_index = {}
        self.checked_plans = set()
        self.logits = None

    def prepare(self, features):
        self.features = frozenset(features)
        if self.phase.width not in range(1, 17) or self.prefix % 64:
            raise ValueError("unsupported local width or unaligned history")
        if "index" in self.features and not self.packed_index:
            for i, layer in enumerate(self.layers):
                if "index" in layer:
                    self.packed_index[i] = tuple(
                        torch.cat((a, b)) for a, b in zip(layer["qkv"], layer["index"]["wk"])
                    )

    def project(self, x, pair, *, swiglu=False):
        w, c = pair
        if (
            x.size(0) == 8
            and "gemm" in self.features
            and (w.shape, swiglu) in (((6144, 16384), False), ((6144, 2048), True))
        ):
            q, r = glm54_ops.quant(x, swiglu=swiglu)
            if w.shape not in self.checked_plans:
                if 27220 not in native_plans(q, r, w, c):
                    raise RuntimeError(f"solution 27220 unavailable for {w.shape}")
                self.checked_plans.add(w.shape)
            return lt(q, r, w, c, 27220)
        return super().project(x, pair, swiglu=swiglu)

    def index_transform(self, x, cs):
        return index_features(x, cs)

    def project_qkv(self, codes, scales, pair, *, indexed=False):
        raise RuntimeError("missing fixed QKV projection plan")

    def loop(self, x, pos):
        angle = pos.float()[:, None, None] * self.text.inv
        cs = angle.cos().bfloat16(), angle.sin().bfloat16()
        shared_indices, first = None, {}
        for slot in range(106):
            if slot in (26, 54):
                before = x
                gate = self.text.gates[int(slot == 54)]
                beta = F.linear(F.rms_norm(x, (HIDDEN,)), *gate).sigmoid()
            i = slot if slot < 54 else slot - 28
            layer = self.layers[i]
            second = 54 <= slot < 82
            indexed = "index" in layer and not second
            index = layer.get("index")
            if indexed:
                a = F.rms_norm(x, (HIDDEN,), layer["pre"], 1.0e-5)
                if "index" in self.features:
                    values, key = self.project_qkv(
                        *glm54_ops.quant(a), self.packed_index[i], indexed=True
                    ).split((2624, 128), dim=-1)
                else:
                    values = self.project(a, layer["qkv"])
                    key = self.project(a, index["wk"])
            elif "gemm" in self.features:
                if "norm_aligned" in self.features:
                    from rms_aligned import project_input

                    codes, row = project_input(x, layer["pre"])
                else:
                    a = F.rms_norm(x, (HIDDEN,), layer["pre"], 1.0e-5)
                    codes, row = glm54_ops.quant(a)
                values = self.project_qkv(codes, row, layer["qkv"])
            else:
                a = F.rms_norm(x, (HIDDEN,), layer["pre"], 1.0e-5)
                values = self.project(a, layer["qkv"])
            qa, kv = values.split((2048, 576), -1)
            q = F.rms_norm(qa, (2048,), layer["qnorm"], 1.0e-5)
            if second:
                selected = first.pop(i)
            else:
                if indexed:
                    key = F.layer_norm(key.float(), (128,), index["ln_w"], index["ln_b"], 1.0e-6)
                    key = self.index_transform(key.bfloat16()[:, None], cs).squeeze(1)
                    keys = self.index_cache(slot, key)
                    query, weights = index_query(a, q, cs, index, self.index_transform, self.project)
                    shared_indices = self.select(query, keys, weights, pos)
                selected = shared_indices
                if 26 <= slot < 54:
                    first[i] = selected
            x = x + self.attention(q, kv, cs, pos, layer, slot, selected)
            h = F.rms_norm(x, (HIDDEN,), layer["post"], 1.0e-5)
            x = x + self.mlp(h, layer)
            if slot in (53, 81):
                x = before + beta * (x - before)
        return F.rms_norm(x, (HIDDEN,), self.text.norm, 1.0e-5)

    def advance(self, ids, *, inspect=False):
        if ids.shape != (self.phase.size,) or not isinstance(self.step, torch.Tensor):
            raise ValueError("expected fixed DP8 graph state")
        self.nidx = self.nmla = self.nwin = 0
        torch._assert_async((self.step < self.steps).all(), "past last step")
        self.position = self.step + self.prefix
        self.ring = self.step % 128
        self.window_order = (self.ring + 1 + torch.arange(128, device=ids.device)) % 128
        pos = self.position.expand(self.phase.width)
        x = self.text.emb[self.phase.shard(ids)]
        if "gemm" in self.features or "index" in self.features:
            out = self.loop(x, pos)
        else:
            out = self.text(x, pos, None, self.index_cache, phase=self)
        if (self.nidx, self.nmla, self.nwin) != (len(self.keys), 106, 28):
            raise RuntimeError("incomplete decode coverage")
        result = self.finish(out, inspect=inspect)
        self.step += 1
        return result

    def finish(self, out, *, inspect=False):
        logits = self.text.logits(self.phase.collect(out))
        torch._assert_async(torch.isfinite(logits).all(), "invalid logits")
        if inspect:
            self.logits = logits
        return logits.argmax(-1)


class ProductOverride:
    def __init__(self, features):
        self.features = features

    def __enter__(self):

        self.original_quant = glm54_ops.quant
        if "row_quant_tiled" in self.features:
            from quant_tune import bs64_quant

            glm54_ops.quant = partial(bs64_quant, self.original_quant)

    def __exit__(self, *_exc):
        glm54_ops.quant = self.original_quant
