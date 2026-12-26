# SPDX-License-Identifier: Apache-2.0
"""BS64 optimization loop candidates on the preserved replay implementation."""

import os

import torch
import torch.nn.functional as F
from hcu_vllm_das.parallel.glm54_decode import flashmla

from bs64_pipeline import OptimizedReplay
from kv_frames import KVFrames


class GoalReplay(OptimizedReplay):
    def __init__(self, text):
        super().__init__(text)
        self.kv_frames = None
        self.projection_plans = None
        self.ipc_transport = None
        self.ipc_sites = 0
        self.local_live = None  # Frozen BS64 specializes out all row masks.

    def allocate(self, batch, prefix, steps):
        from numa_host import gpu_numa_node, local_first_touch, record_history

        device_index = self.text.emb.device.index
        if os.environ.get("BS64_PIN_HOST_NUMA") == "1":
            with local_first_touch(device_index) as (pci, node):
                super().allocate(batch, prefix, steps)
        else:
            pci, node = gpu_numa_node(device_index)
            super().allocate(batch, prefix, steps)
        record_history(self, pci, node)

    def prepare(self, features):
        super().prepare(features)
        projection_features = {name[5:] for name in self.features if name.startswith("proj_")}
        if projection_features:
            from projection_plans import ProjectionPlans

            if self.projection_plans is None:
                self.projection_plans = ProjectionPlans()
            weights = {
                "qkv": [layer["qkv"][0] for layer in self.layers],
                "qkv_index": [pair[0] for pair in self.packed_index.values()],
                "shared_gate": [layer["gate_up"][0] for layer in self.layers if "packed" in layer],
                "qb": [layer["qb"][0] for layer in self.layers],
            }
            for name in sorted(projection_features):
                self.projection_plans.prepare(name, weights[name])
        packed = "kv_packed" in self.features
        direct = "kv_direct_match" in self.features
        if direct and "kv_frames" not in self.features:
            raise ValueError("kv_direct_match requires kv_frames")
        if packed and not {"kv_frames", "native_fp8_mla"} <= self.features:
            raise ValueError("kv_packed requires kv_frames and native_fp8_mla")
        if "kv_frames" in self.features:
            fp8 = "native_fp8_mla" in self.features
            cache = self.kv_frames
            if cache is None or cache.fp8 != fp8 or cache.packed != packed or cache.direct != direct:
                self.kv_frames = KVFrames(self, fp8=fp8, packed=packed, direct=direct)
        if "ipc_merge" in self.features and self.ipc_transport is None:
            from ep_ipc_bench import IpcTransport

            self.ipc_transport = IpcTransport(os.environ["BS64_IPC_LIB"], self.expert.group)

    def reset(self):
        super().reset()
        if self.kv_frames is not None:
            self.kv_frames.reset()

    def project_qkv(self, codes, scales, pair, *, indexed=False):
        label = "qkv_index" if indexed else "qkv"
        if f"proj_{label}" in self.features:
            return self.projection_plans.project(label, codes, scales, pair)
        return super().project_qkv(codes, scales, pair, indexed=indexed)

    def project(self, x, pair, *, swiglu=False):
        if not swiglu and x.size(0) == 8 and self.projection_plans is not None:
            label = {(4096, 6144): "shared_gate", (16384, 2048): "qb"}.get(pair[0].shape)
            if label is not None and f"proj_{label}" in self.features:
                from hcu_vllm_das.parallel import glm54_ops

                return self.projection_plans.project(label, *glm54_ops.quant(x), pair)
        return super().project(x, pair, swiglu=swiglu)

    def advance(self, ids, *, inspect=False):
        if "kv_frames" in self.features:
            self.kv_frames.begin(self.step)
        self.ipc_sites = 0
        self.ep_packet_calls = self.split_calls = 0
        result = super().advance(ids, inspect=inspect)
        if "ipc_merge" in self.features and self.ipc_sites != 103:
            raise RuntimeError("incomplete IPC expert coverage")
        if "fused_ep_packet" in self.features and self.ep_packet_calls != 103:
            raise RuntimeError("incomplete fused EP packet coverage")
        return result

    def select(self, q, keys, w, pos):
        ids = super().select(q, keys, w, pos)
        self.kv_frames.register(ids, self.nidx - 1)
        return ids

    def index_transform(self, x, cs):
        if "c4_index" not in self.features:
            return super().index_transform(x, cs)
        from hcu_vllm_das.parallel import glm54_c4

        if x.shape[:2] not in ((8, 1), (8, 32)) or x.size(2) != 128:
            raise ValueError("unexpected BS64 C4 index geometry")
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        glm54_c4.launch("index_rope", (x.contiguous(), *cs, out), x.size(0), x.size(1))
        return out

    def finish(self, out, *, inspect=False):
        if "greedy_reduce" in self.features and not inspect:
            from sharded_logits import greedy

            return greedy(self.text, self.phase.collect(out))
        return super().finish(out, inspect=inspect)

    def mlp(self, h, layer):
        from routed_packet import PACKET_PLANS
        from wire_ep import expert_mlp

        packet_plan = None
        if "fused_ep_packet" in self.features and "packed" in layer:
            packet_plan = PACKET_PLANS[len(h)]
            self.ep_packet_calls += 1
        merge = self.ipc_transport.merge if "ipc_merge" in self.features else None
        if "packed" in layer and merge is not None:
            self.ipc_sites += 1
        return expert_mlp(
            self.expert,
            h,
            layer,
            self.project,
            gate_only="gate_schedule" in self.features,
            serial_shared="serial_shared" in self.features,
            ipc_merge=merge,
            valid_rows=self.local_live if packet_plan is not None else self.reference_size,
            packet_plan=packet_plan,
        )

    def attention(self, qr, kv, cs, pos, layer, slot, selected):
        if "kv_frames" not in self.features:
            return super().attention(qr, kv, cs, pos, layer, slot, selected)
        latent = F.rms_norm(kv[:, :512], (512,), layer["knorm"], 1.0e-5)
        second = 54 <= slot < 82
        bank = slot - 28 if second else slot
        dst, position = (self.swa[slot], self.ring) if second else (self.tail[slot], self.step)
        from rope_io import write_kv

        write_kv(kv, latent, *cs, dst, position, self.local_live)
        if second:
            self.nwin += 1
        frames = self.kv_frames.update(self, slot, bank, selected)
        q = self.project(qr, layer["qb"]).view(-1, 64, 256)
        wk, wv = layer["absorbed_kb"]
        fp8 = self.kv_frames.fp8
        if fp8 and "fused_absorb_q" in self.features:
            from absorb_gemm import query_fp8

            query = query_fp8(q, wk, (16, 128, 64, 4), *cs)
        else:
            latent = torch.bmm(q[:, :, :192].transpose(0, 1), wk).transpose(0, 1)
            from rope_io import prepare_query

            query = prepare_query(q, latent, *cs, fp8=fp8)
        table, lens, tile, *splits = self.kv_frames.metadata(frames, 2176 if second else 2048)
        if fp8:
            cache = frames.view(torch.float8_e4m3fn).view(-1, 64, 1, 576)
            descale = self.kv_frames.descale
            out = flashmla.attend((query, cache, table, lens, 512, tile, *splits), descale, descale)
        else:
            out, _ = flashmla.flash_mla.flash_mla_with_kvcache(
                q=query,
                k_cache=frames.view(-1, 64, 1, 576),
                block_table=table,
                cache_seqlens=lens,
                head_dim_v=512,
                tile_scheduler_metadata=tile,
                softmax_scale=1 / 16,
                causal=True,
                is_fp8_kvcache=False,
            )
            out = out[:, 0]
        if "direct_wv" in self.features:
            y = q.new_empty((len(q), 64, 256))
            torch.bmm(out.transpose(0, 1), wv, out=y.transpose(0, 1))
            y = y.reshape(len(q), -1)
        else:
            y = torch.bmm(out.transpose(0, 1), wv).transpose(0, 1).reshape(len(q), -1)
        self.nmla += 1
        return self.project(y, layer["out"])
