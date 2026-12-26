# SPDX-License-Identifier: Apache-2.0
"""DP8 physical buckets with a device-side valid prefix."""

import torch
import torch.nn.functional as F
from hcu_vllm_das.parallel import glm54_c4, glm54_ops
from hcu_vllm_das.parallel.glm54_decode import dense

from buckets import Bucket
from gemm_repair import lt, native_plans
from goal_pipeline import GoalReplay
from routed_packet import PACKET_PLANS
from verify_projection_kernels import split_mm

PACKET_PLANS.update({m: (Bucket(m).tile, 4) for m in range(1, 17)})


class BatchReplay(GoalReplay):
    def __init__(self, text):
        super().__init__(text)
        torch.cuda.synchronize()
        # Drop only the temporary all-gather result in the copied dictionaries.
        # Both the IPC source shard and the two absorbed weights remain bound.
        freed = 0
        for local, original in zip(self.layers, text.layers, strict=True):
            assert local is not original and "absorbed_kb" in local
            assert local["kb"][0].data_ptr() != original["kb"][0].data_ptr()
            assert local["kb"][0].shape == (64 * 448, 512)
            freed += sum(t.numel() * t.element_size() for t in local["kb"])
            del local["kb"]
        assert all("kb" in layer for layer in text.layers)
        torch.cuda.empty_cache()
        print(
            f"rank={self.rank} discarded_replica_bytes={freed} free={torch.cuda.mem_get_info()[0]}",
            flush=True,
        )

    def prepare(self, features):
        m = self.phase.width
        if self.phase.size != Bucket(m).size or self.bucket.width != m:
            raise ValueError("inconsistent DP geometry")
        if self.kv_frames is not None and (
            self.kv_frames.direct != ("kv_direct_match" in features)
            or self.kv_frames.packed != ("kv_packed" in features)
        ):
            self.kv_frames = None
            torch.cuda.empty_cache()
        super().prepare(features)
        if not hasattr(self, "solutions"):
            self.solutions = {}
        if self.ipc_transport is not None and self.ipc_transport.rows != m:
            raise ValueError("wrong sparse EP library")

    def index_transform(self, x, cs):
        if "c4_index" not in self.features:
            return super().index_transform(x, cs)
        m, heads, d = x.shape
        assert m == self.phase.width and heads in (1, 32) and d == 128
        if m % 4:
            # C4 launches groups of four. Only pad the independent rotary transform.
            x, *cs = [F.pad(t, (0, 0, 0, 0, 0, self.bucket.rotary_rows - m)) for t in (x, *cs)]
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        glm54_c4.launch("index_rope", (x.contiguous(), *cs, out), len(x), heads)
        return out[:m]

    def project_qkv(self, codes, scales, pair, *, indexed=False):
        if "plans" in self.features:
            return split_mm(codes, scales, pair, (64, 256, 4, 4) if len(codes) <= 4 else (32, 256, 2, 2))
        w, c = pair
        m = len(codes)
        q = F.pad(codes, (0, 0, 0, 32 - m))
        return ((torch._int_mm(q, w.T)[:m].float() * scales[:, None]) * c.T).bfloat16()

    def project(self, x, pair, *, swiglu=False):
        shape = tuple(pair[0].shape)
        if "lt27220" in self.features and shape in ((6144, 16384), (6144, 2048)):
            q, r = glm54_ops.quant(x, swiglu=swiglu)
            key = (len(x), shape)
            if key not in self.solutions:
                self.solutions[key] = 27220 in native_plans(q, r, *pair)
                if self.rank == 0:
                    print(f"Lt 27220 {key} available={self.solutions[key]}", flush=True)
            if self.solutions[key]:
                return lt(q, r, *pair, 27220)
            return split_mm(q, r, pair, (32, 256, 2, 2))
        if not swiglu and "plans" in self.features and shape in ((16384, 2048), (4096, 6144)):
            if len(x) == 1 and shape == (4096, 6144):
                return dense.project(x, pair)
            config = (32, 256, 1, 2) if shape == (16384, 2048) else (32, 256, 2, 2)
            return split_mm(*glm54_ops.quant(x), pair, config)
        # Preserve native Lt choices and the single-row GEMV for the other projections.
        return dense.project(x, pair, swiglu=swiglu)
