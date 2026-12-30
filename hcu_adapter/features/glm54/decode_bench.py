# SPDX-License-Identifier: Apache-2.0
"""Zero-history performance measurements only. No external KV restore."""
from dataclasses import dataclass

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import DecodeBenchConnector

from .ifb_config import fake_decode, hisparse
from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import DecodeBenchConnectorMetadata


@dataclass
class SparseMetadata(DecodeBenchConnectorMetadata):
    owners: dict[str, int]


def clear_blocks(cache, index, blocks, packed):
    """Clear only allocated physical blocks, including their private DSA rows."""
    if (cache.ndim != 4 or cache.shape[1] != 1 or cache.shape[3] != 320
            or cache.dtype != torch.bfloat16 or not cache.is_contiguous()):
        raise ValueError("Unrecognized GLM54 KV layout")
    count, _, size, _ = cache.shape
    raw = cache.view(torch.uint8).view(-1)
    # NativeDP densely repacks 576 bytes into the 640-byte backing store.
    # The MTP draft layer retains 64 bytes of padding between successive rows.
    width = 576 if packed else 640
    raw[:count * size * width].view(count, size * width).index_fill_(0, blocks, 0)
    if index is not None:
        if index.size(0) < count * size or index.size(1) != 128 or not index.is_contiguous():
            raise ValueError("Truncated or strided GLM54 DSA cache")
        index[:count * size].view(count, -1).index_fill_(0, blocks, 0)


class Glm54DecodeBenchConnector(DecodeBenchConnector):
    """Keep vLLM's allocation and matching, also initialize non-registered state."""

    def __init__(self, vllm_config, role, kv_cache_config):
        cfg = vllm_config
        transfer = cfg.kv_transfer_config
        if (not fake_decode(cfg) or cfg.model_config.hf_config.model_type != "glm_loop"
                or cfg.load_config.load_format != "glm54_ipc"
                or cfg.parallel_config.data_parallel_size != 8
                or cfg.cache_config.enable_prefix_caching
                or cfg.cache_config.kv_offloading_size is not None
                or transfer.kv_connector_extra_config):
            raise ValueError("GLM54 benchmark requires DP8, no prefix cache, no offload or fill options")
        super().__init__(vllm_config, role, kv_cache_config)
        self.mtp = cfg.speculative_config is not None
        self.sparse = cfg.model_config.max_model_len > 2048
        self.rank = cfg.parallel_config.data_parallel_rank

        self.owners = None
        self.active = set()
        self.telemetry = None
        if hisparse(cfg):
            from .hs_cache import Owners
            from .hs_profile import history_stride
            self.owners = Owners(cfg.scheduler_config.max_num_seqs, history_stride(cfg.model_config.max_model_len) - 1)

    def build_connector_meta(self, scheduler_output):
        meta = super().build_connector_meta(scheduler_output)
        if self.owners is None:
            return meta
        if scheduler_output.preempted_req_ids:
            raise RuntimeError("HiSparse benchmark does not permit preemption")
        lanes = self.owners.update(scheduler_output.finished_req_ids, meta.reqs_to_fill)
        return SparseMetadata(reqs_to_fill=meta.reqs_to_fill, owners=lanes)

    def get_finished(self, finished_req_ids):
        if self.owners is not None and finished_req_ids and self.telemetry is not None:
            self.active.difference_update(finished_req_ids)
            if not self.active:
                hs, steps = self.telemetry
                print(f"GLM54 HiSparse drained rank={self.rank} graphs={steps.tolist()} "
                      f"full{hs.full_width}={hs.full_count.item()} hits={hs.matches.tolist()}", flush=True)
        return super().get_finished(finished_req_ids)

    def start_load_kv(self, forward_context, **kwargs):
        worker = self.connector_worker
        for req, (groups, num_tokens) in self._connector_metadata.reqs_to_fill.items():
            layers = indexed = draft = 0
            for group, ids in enumerate(groups):
                if not ids:
                    continue
                names = worker.group_to_layers[group]
                if not names:
                    raise RuntimeError("Unbound GLM54 KV group")
                first = worker.kv_caches[names[0]]
                if min(ids) < 0 or max(ids) >= len(first):
                    raise RuntimeError("Invalid physical block")
                blocks = torch.tensor(sorted(set(ids)), device=first.device, dtype=torch.long)
                for name in names:
                    cache = worker.kv_caches[name]
                    layer = forward_context.no_compile_layers[name]
                    if cache.data_ptr() != layer.kv_cache.data_ptr() or len(cache) != len(first):
                        raise RuntimeError("Detached GLM54 KV bank")
                    is_draft = name.startswith("draft.")
                    if not is_draft and self.owners is not None:
                        hs = layer.glm54_hs
                        self.active.add(req)
                        self.telemetry = (hs, layer.glm54_steps)
                        lane = self._connector_metadata.owners[req]
                        hs.bind(lane, ids[0], blocks, cache.shape[2])
                        print(f"GLM54 HiSparse bind rank={self.rank} lane={lane} first={ids[0]}", flush=True)
                        layers += 106
                        indexed += len(hs.keys)
                        continue
                    if not is_draft:
                        index = getattr(layer, "glm54_index", None)
                        if hasattr(layer, "glm54_steps"):
                            print(f"GLM54 NativeDP replays rank={self.rank} states={layer.glm54_steps.tolist()}",
                                  flush=True)
                    else:
                        state = layer.ifb
                        if state.source == name and "index" in state.weights and state.index is None:
                            state.index = cache.new_empty((len(cache) * state.block + 1, 128))
                        index = state.index
                    clear_blocks(cache, index, blocks, not is_draft)
                    layers += 1
                    indexed += int(index is not None)
                    draft += int(name.startswith("draft."))
            if layers != 106 + self.mtp or draft != int(self.mtp) or (self.sparse and indexed != 21 + self.mtp):
                raise RuntimeError(f"Incomplete GLM54 benchmark fill: {layers=} {indexed=} {draft=}")
            print(f"GLM54 fake rank={self.rank} tokens={num_tokens} "
                  f"layers={layers} index={indexed} draft={draft}", flush=True)
