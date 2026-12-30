# SPDX-License-Identifier: Apache-2.0
"""Bridge the packed GLM Loop text model to vLLM 0.33's V1 runner."""
import os

import torch
from torch import nn
from vllm.distributed import get_tp_group, get_ep_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention

from .preload import bind_weights
from .model import LoopText, HEADS, LIMIT, TOP_K


def token_pages(buf, block_size, fp8=False, compact=False):
    """LBNHC is exposed as [block, head, token, K+V]. Never copy KV writes."""
    # The IPC owner uses the default BF16 allocator. GLM owns the payload
    # format, as in the packed PCP path. Four storage heads give 4096 B/token,
    # exactly the space of eight FP8 storage heads. The model still has 64 heads.
    if compact:
        if not fp8 or buf.dtype != torch.bfloat16 or buf.ndim != 4 or buf.shape[1:] != (1, block_size, 320):
            raise ValueError("invalid compact GLM graph pages")
        if not buf.is_contiguous():
            raise ValueError("expected contiguous single-head KV")
        return buf.view(torch.uint8).view(-1, 640)
    heads = HEADS // 2 if fp8 else HEADS
    if (buf.dtype != torch.bfloat16 or buf.ndim != 4
            or buf.shape[1:] != (heads, block_size, 512)
            or not buf.transpose(1, 2).is_contiguous()):
        raise ValueError(f"unexpected KV layout {buf.shape} {buf.stride()} {buf.dtype}")
    view = buf.transpose(1, 2).view(-1, heads, 2, 256)
    return view.view(torch.uint8) if fp8 else view


def decode_profile(config):
    options = (config.additional_config or {}).get("glm54_decode", {})
    if not isinstance(options, dict) or options.keys() - {"profile", "cudagraph"}:
        raise ValueError("glm54_decode accepts only profile and cudagraph")
    profile = options.get("profile")
    if profile not in (None, "fp8_flashmla"):
        raise ValueError("unsupported GLM54 decode profile")
    graph = options.get("cudagraph", False)
    if not isinstance(graph, bool) or (graph and profile is None):
        raise ValueError("cudagraph requires a boolean and the fp8_flashmla profile")
    if graph and os.getenv("GLM54_DECODE_LL", "0") != "0":
        raise ValueError("online CUDAGraph requires RCCL, disable GLM54_DECODE_LL")
    if profile is None:
        return False
    if config.parallel_config.prefill_context_parallel_size != 1 or config.speculative_config is not None:
        raise ValueError("fp8_flashmla profile requires non-PCP serving without speculation")
    for key in ("GLM54_DECODE_FP8", "GLM54_DECODE_FAST", "GLM54_DECODE_FLASHMLA",
                "HCU_ADAPTER_GLM54_PHASE_PARALLEL"):
        if key in os.environ and os.environ[key] != "1":
            raise ValueError(f"{key} conflicts with fp8_flashmla profile")
    scale = os.getenv("GLM54_MLA_KV_SCALE", "1")
    try:
        unit_scale = float(scale) == 1.0
    except ValueError:
        unit_scale = False
    if not unit_scale:
        raise ValueError("fp8_flashmla profile requires GLM54_MLA_KV_SCALE=1")
    return True


class GlmLoopForConditionalGeneration(nn.Module):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        cfg = vllm_config
        pc = cfg.parallel_config
        from .ipc_loader import serving_mode
        from .ifb_config import DIRECT, FORMAT, IFB_FORMATS, PHASE_FORMATS
        fmt = cfg.load_config.load_format
        self.ifb = fmt in IFB_FORMATS
        if self.ifb:
            from vllm.distributed import get_dp_group
            from .ifb import IFBStack, make_slots
            from .ifb_config import slot_plan
            from .preload import use_default_08
            use_default_08()
            if (serving_mode(pc) != "dp" or cfg.model_config.dtype != torch.bfloat16
                    or cfg.cache_config.cache_dtype not in ("auto", "bfloat16")):
                raise ValueError("GLM54 IFB expects DP8 EP8 with BF16 backing for E4M3")
            self.text = LoopText(cfg.model_config.model, get_dp_group().device_group,
                                 get_ep_group().device_group, ipc_only=fmt == FORMAT)
            plan = slot_plan(self.text.indexers)
            # Cache daemon tensors are published under slots.<i>._{k,v}_scale.
            self.slots = make_slots(cfg, plan)
            self.model = IFBStack(vllm_config=cfg, plan=plan,
                                  names=tuple(slot.layer_name for slot in self.slots))
            return
        mode = serving_mode(pc) if fmt in PHASE_FORMATS else None
        self.native_dp = mode == "dp"
        self.pcp = mode == "pcp"
        self.decode_profile = decode_profile(cfg) or self.native_dp
        self.online_graph = self.native_dp or (cfg.additional_config or {}).get("glm54_decode", {}).get("cudagraph", False)
        if self.decode_profile and not self.native_dp and (cfg.model_config.max_model_len > 2048
                                    or cfg.scheduler_config.max_num_seqs > (128 if self.online_graph else 16)):
            raise ValueError("fp8_flashmla profile is validated for max length 2048 and up to 16 sequences (128 with graph)")
        if self.decode_profile or (os.getenv("HCU_ADAPTER_GLM54_PHASE_PARALLEL") == "1"
                                   and os.getenv("GLM54_DECODE_FAST") == "1"):
            from .runtime import decode_library
            decode_library()
        # The example preload publishes the static 08 layout. Its packed
        # experts also require the phase runner on the ipc_cache test path.
        static_ipc = cfg.load_config.load_format == "ipc_cache"
        if self.decode_profile or self.pcp or static_ipc:
            from .preload import use_default_08
            use_default_08()
        self.graph_libs = None
        if self.online_graph:
            from .runtime import graph_libraries
            rows = cfg.scheduler_config.max_num_seqs
            if self.native_dp and cfg.speculative_config is not None:
                rows *= cfg.speculative_config.num_speculative_tokens + 1
            self.graph_libs = graph_libraries(rows * (8 if self.native_dp else 1))
        self.decode_fp8 = self.decode_profile or os.getenv("GLM54_DECODE_FP8") == "1"
        if self.decode_fp8 and (self.pcp or not (
                self.decode_profile or (os.getenv("HCU_ADAPTER_GLM54_PHASE_PARALLEL") == "1"
                                        and os.getenv("GLM54_DECODE_FAST") == "1"))):
            raise ValueError("FP8 decode requires the optimized phase runner")
        spec = cfg.speculative_config
        dflash = (spec is not None and spec.method == "custom_class"
                  and spec.model == "hcu_adapter.features.glm54.dflash2.Proposer"
                  and spec.num_speculative_tokens == 7 and self.decode_fp8
                  and os.getenv("GLM54_DECODE_FLASHMLA") == "1"
                  and cfg.model_config.max_model_len <= 2048)
        opts = {}
        group = get_tp_group()
        if self.native_dp:
            from vllm.distributed.parallel_state import get_dp_group
            from .native_dp import check
            self.dp_widths = check(cfg)
            self.mtp = spec is not None
            from .ifb_config import fake_decode, hisparse, fast_hisparse
            self.hs_fast = fast_hisparse(cfg)
            self.hs_radix = bool((cfg.additional_config or {}).get("glm54_hs_radix", False))
            self.hs_wide = bool((cfg.additional_config or {}).get("glm54_hs_wide", False))
            self.hs_hip = bool((cfg.additional_config or {}).get("glm54_hs_hip", False))
            self.hs_lock = bool((cfg.additional_config or {}).get("glm54_hs_lock", False))
            self.hs_count = cfg.scheduler_config.max_num_seqs if hisparse(cfg) else 0
            from .hs_profile import tuned_bench
            self.fake_decode = fake_decode(cfg)
            self.tuned_bench = tuned_bench(cfg)
            self.dp_limit = cfg.model_config.max_model_len
            self.dp_head = None
            group = get_dp_group()
        elif self.pcp:
            from .pcp import check
            from vllm.distributed.parallel_state import get_pcp_group
            from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
            check(cfg)
            group = get_pcp_group()

            class Glm54PageBackend(TritonAttentionBackend):
                @classmethod
                def supports_pcp(cls):
                    return True

            opts["attn_backend"] = Glm54PageBackend
        elif not (pc.tensor_parallel_size == 8 and pc.enable_expert_parallel
                and pc.pipeline_parallel_size == pc.data_parallel_size == 1
                and not pc.enable_eplb and (spec is None or dflash)
                and cfg.model_config.enforce_eager and cfg.model_config.max_model_len <= LIMIT
                and (cfg.scheduler_config.max_num_seqs <= 8 or (
                    self.decode_fp8 and (self.decode_profile or os.getenv("GLM54_DECODE_FLASHMLA") == "1")
                    and not dflash))
                and not cfg.cache_config.enable_prefix_caching
                and cfg.model_config.dtype == torch.bfloat16
                and cfg.cache_config.cache_dtype in ("auto", "bfloat16")):
            raise ValueError("GLM54 text path requires eager TP8+EP8, BF16, multi-wave batches require phase FlashMLA, no prefix cache or MTP")
        # The preload daemon uses the regular loader. IPC consumers must never
        # read the checkpoint, even if the loader attempts a fallback.
        self.text = LoopText(
            cfg.model_config.model, group.device_group, get_ep_group().device_group,
            ipc_only=fmt == "glm54_ipc" or static_ipc or (self.decode_profile and fmt != DIRECT),
        )
        self.phased = static_ipc or self.decode_profile or os.environ.get("HCU_ADAPTER_GLM54_PHASE_PARALLEL") == "1"
        self.runner = None
        self.block_size = cfg.cache_config.block_size
        self.index_pages = {}
        self.logged_sparse = False
        tiered = self.pcp and os.getenv("GLM54_HOST_KV", "1") == "1"
        heads, width = ((1, 64) if tiered else (3, 128)) if self.pcp else (HEADS, 256)
        if self.decode_fp8:
            heads = HEADS // 2
        if self.online_graph:
            heads, width = 1, 160
        if tiered and os.getenv("GLM54_C4", "1") == "1":
            from hcu_vllm_das.parallel import glm54_c4, glm54_c4_lib
            if glm54_c4_lib.C4_ABI != 1:
                raise RuntimeError("GLM54 requires the packaged C4 ABI 1")
            if (cfg.additional_config or {}).get("glm54_prefill"):
                raise ValueError("Use the packaged GLM54 C4 kernels without a library override")
            glm54_c4.library()
            # Each cache slot backs a contiguous 612-byte packet. Index keys
            # use separate BF16 pages. Preserve the original number of slots.
            heads, width = 1, 160
        self.slots = nn.ModuleList([
            Attention(heads, width, 1 / 16,
                      num_kv_heads=heads, **opts,
                      cache_config=cfg.cache_config, prefix=f"model.layers.{i}.self_attn.attn")
            for i in range(1 if self.native_dp and self.hs_count else 106)
        ])

        if self.native_dp and self.hs_count:
            # IPC publishes per-slot scale buffers under all 106 module names.
            # Only the first slot registers a physical vLLM attention cache.
            self.slots.extend(nn.Module() for _ in range(105))

    def load_weights(self, weights):
        # The core iterator would materialize all ranks' shards. The adapter
        # instead uses the pinned index and reads the rank's own tensors.
        self.text.read()
        return set()

    def embed_input_ids(self, input_ids):
        bind_weights(self.text)
        return self.text.emb[input_ids.long()]

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        bind_weights(self.text)
        x = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        if self.ifb:
            return self.model(x, positions)
        ctx = get_forward_context()
        metadata = ctx.attn_metadata
        if self.native_dp:
            if self.dp_head is None:
                # The memory probe also calls the sampler before KV binding.
                from hcu_vllm_das.parallel.glm54_parallel import gather
                self.dp_head = gather(self.text.head, self.text.tp)
            if self.runner is None:
                if not self.slots[0].kv_cache.numel():
                    if metadata:
                        raise RuntimeError("missing GLM54 DP KV binding")
                    return torch.zeros_like(x)
                from .native_dp import NativeDP
                pages = [token_pages(s.kv_cache, self.block_size, True, True) for s in (self.slots[:1] if self.hs_count else self.slots)]
                self.runner = NativeDP(self.text, pages, self.block_size, self.graph_libs, self.dp_widths, self.dp_limit)
                self.runner.mtp = self.mtp
                self.runner.bench = self.fake_decode or bool(self.hs_count)
                self.runner.replayed = positions.new_zeros(max(32, max(self.dp_widths)) + 1, dtype=torch.long) if self.runner.bench else None
                if self.fake_decode:
                    self.slots[0].glm54_steps = self.runner.replayed
                if self.hs_count:
                    from .hs_cache import SparseStore
                    self.runner.hs = SparseStore(self.runner, self.hs_count, real=not self.fake_decode,
                                                 fast=self.hs_fast, lock=self.hs_lock,
                                                 hip=self.hs_hip, wide=self.hs_wide,
                                                 verify=max(self.dp_widths) // self.hs_count)
                    self.runner.hs.radix = self.hs_radix
                    from .hs_profile import enabled
                    self.runner.hs.over = enabled("GLM54_HS_OVER", self.tuned_bench)
                    self.runner.hs.compact = enabled("GLM54_HS_MLA_COMPACT", self.tuned_bench)
                    if enabled("GLM54_DSA10", self.tuned_bench):
                        from .hs_dsa10 import install as install_dsa10
                        install_dsa10(self.runner)
                    if self.hs_radix and self.hs_wide and self.hs_fast and max(self.dp_widths) in (32, 48, 64):
                        from .hs_balance import install
                        install(self.runner)
                    self.slots[0].glm54_hs = self.runner.hs
                elif self.runner.sparse_dp:
                    for i, index in self.runner.index_pages.items():
                        self.slots[i].glm54_index = index
            return self.runner.forward(x, positions, ctx, self.slots[0].layer_name)
        if self.pcp:
            from .pcp import CURRENT
            from .pcp_forward import PCPForward
            manager = CURRENT.get()
            if manager is None:
                # Eager v2 dummy/capacity probes do not have a scheduled batch.
                # A real inference step always goes through Manager.partition_batch.
                if metadata and any((t >= 0).any().item() for t in ctx.slot_mapping.values()):
                    raise RuntimeError("missing native GLM PCP batch")
                return torch.zeros_like(x)
            if self.runner is None:
                self.runner = PCPForward(self.text, self.slots, self.block_size)
            return self.runner(x, positions, manager)
        if not metadata:
            from .preload import static_layout
            if self.phased and static_layout() is not None:
                # An eager capacity probe has no real tokens or bound KV cache.
                if any((t >= 0).any().item() for t in (ctx.slot_mapping or {}).values()):
                    raise RuntimeError("missing GLM54 attention metadata")
                return torch.zeros_like(x)
            # Memory profiling before KV binding uses a standalone, causal prompt.
            state = {}
            positions = torch.arange(len(x), device=x.device)
            def cache(slot, kv):
                if 26 <= slot < 54:
                    state[slot] = kv
                return [state[slot-28], kv] if 54 <= slot < 82 else [kv]
            return self.text(x, positions, cache)
        name = self.slots[0].layer_name
        meta = metadata[name]
        starts = meta.query_start_loc.tolist()
        if positions.ndim != 1 or not starts or starts[0] != 0 or starts[-1] != len(x):
            raise ValueError("expected unpadded text batches")
        if self.phased:
            if self.runner is None:
                from .phase import PhaseRunner
                pages = [token_pages(s.kv_cache, self.block_size, self.decode_fp8, self.online_graph) for s in self.slots]
                self.runner = PhaseRunner(self.text, pages, self.block_size,
                                          decode_profile=self.decode_profile, online_graph=self.online_graph,
                                          graph_libs=self.graph_libs)
            return self.runner(x, positions, starts, meta.block_table, ctx.slot_mapping[name])
        # Sequence-local masks, block tables and gate states must not mix.
        outputs = []
        for row, (start, end) in enumerate(zip(starts, starts[1:])):
            if start == end:
                continue
            pos = positions[start:end]
            total = int(pos[-1]) + 1
            if total > LIMIT or total < len(pos):
                raise ValueError("unsupported sequence length")
            logical = torch.arange(total, device=x.device)
            offsets = meta.block_table[row, logical // self.block_size].long() * self.block_size
            read = offsets + logical % self.block_size
            write = ctx.slot_mapping[name][start:end].long()
            # The full-attention specs share one scheduler block table.
            def storage(i):
                return token_pages(self.slots[i].kv_cache, self.block_size)

            def cache(slot, kv):
                page = storage(slot)
                page.index_copy_(0, write, kv.transpose(1, 2).contiguous())
                current = page.index_select(0, read).transpose(1, 2)
                if 54 <= slot < 82:
                    return [storage(slot-28).index_select(0, read).transpose(1, 2), current]
                return [current]

            def index_cache(slot, key):
                if slot not in self.index_pages:
                    self.index_pages[slot] = key.new_empty((len(storage(slot)), 128))
                page = self.index_pages[slot]
                page.index_copy_(0, write, key)
                if total <= TOP_K:
                    return None
                return page.index_select(0, read)

            outputs.append(self.text(x[start:end], pos, cache, index_cache))
            if total > TOP_K and not self.logged_sparse:
                self.logged_sparse = True
                print(f"rank={self.text.rank} DSA top_k={TOP_K} total={total} "
                      f"index_pages={len(self.index_pages)}", flush=True)
        return torch.cat(outputs)

    def compute_logits(self, hidden_states):
        if self.ifb:
            return self.lm_head(hidden_states).float()
        if self.native_dp:
            if self.hs_fast:
                from .hs_fast import head
                if hasattr(getattr(self, "lm_head", None), "project_words"):
                    return self.lm_head.project_words(hidden_states)
                return head(hidden_states, self.dp_head)
            return nn.functional.linear(hidden_states, self.dp_head).float()
        return self.text.logits(hidden_states)
