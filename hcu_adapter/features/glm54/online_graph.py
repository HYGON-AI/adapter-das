# SPDX-License-Identifier: Apache-2.0
"""Online Decode on eight DP ranks using scheduler-owned KV slots."""
import copy

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from hcu_vllm_das.parallel.glm54_parallel import Phase

from .model import TOP_K
from .online_kv import StepKV, prepare_query
from .online_ops import Projection, expert_partial, tie_order
from .phase import GraphVerificationError


@triton.jit
def _ordered_sum(Received, Shared, Output, N: tl.constexpr):
    # Reproduce the single-request rank-0 FP32 addition order measured on
    # the gfx938 eight-card reference. Keep it fixed across DP migrations.
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    acc = tl.load(Received + N + i)
    for source in tl.static_range(7):
        rank = (3, 2, 4, 6, 5, 7, 0)[source]
        acc += tl.load(Received + rank * N + i)
    tl.store(Output + i, acc + tl.load(Shared + i).to(tl.float32))


def bucket_width(size):
    """Bound the number of shape-specific graph pools on a serving worker."""
    if not 1 <= size <= 128:
        raise ValueError("expected 1..128 single-token requests")
    return next(w for w in (1, 2, 4, 8, 12, 16) if size <= 8 * w)


class ReplayCounterError(RuntimeError):
    """All ranks completed the counter vote and must retire this worker."""


class OnlineDecodeGraph:
    """Single replay for all live Decode tokens, including mixed CP/DP steps."""

    def __init__(self, runner):
        if runner.flashmla is None or runner.expert is None or runner.expert.ll is not None:
            raise ValueError("online graph requires FP8 FlashMLA and RCCL static EP")
        if runner.expert.e != 33:
            raise ValueError("online graph requires 33 expert slots per rank")
        self.runner = runner
        self.graphs = {}
        self.failed = False
        self._can_close = True
        # vLLM 0.33 clears this weak registry before destroying process groups.
        # Keep collective teardown out of Python destructors.
        from vllm.compilation.cuda_graph import CUDAGraphWrapper
        CUDAGraphWrapper._all_instances.add(self)

    def clear_graphs(self):
        if not self._can_close:
            # An uncoordinated worker failure may have invalidated the device
            # or communicator. Leave those resources to process teardown.
            return
        hs = getattr(self.runner, "hs", None)
        if hs is not None and self.graphs:
            print(f"GLM54 HiSparse stats rank={self.runner.rank} graphs={self.runner.replayed.tolist()} "
                  f"full{hs.full_width}={hs.full_count.item()} hits={hs.matches.tolist()}", flush=True)
        self.runner.release_prompt("prompt_graph")
        self.runner.release_prompt("prompt_wave")
        for width in sorted(self.graphs):
            self.graphs[width].close()
        self.graphs.clear()

    def __call__(self, x, positions, table, write, rows):
        size = len(rows)
        if len(x) != size or len(write) != size:
            raise ValueError("expected 1..128 single-token requests")
        width = bucket_width(size)
        if self.failed:
            raise RuntimeError("online Decode worker requires restart")
        try:
            if width not in self.graphs:
                self.graphs[width] = DecodeBucket(self.runner, width, x, positions)
            return self.graphs[width](x, positions, table, write, rows)
        except GraphVerificationError:
            # All workers completed the DP vote and can close in EP order.
            self.graphs.pop(width).close()
            raise
        except ReplayCounterError:
            # Refuse further replay. All ranks can still drain every cached
            # width together in the normal vLLM shutdown callback.
            self.failed = True
            raise
        except Exception:
            self.failed = True
            self._can_close = False
            raise


class DecodeBucket:
    def __init__(self, runner, width, x, positions):
        # Do not let a subsequent CP step change captured state.
        r = self.runner = copy.copy(runner)
        # A Decode bucket must not pin a superseded prompt graph pool.
        r.prompt_graph = r.prompt_wave = None
        self.width = width
        # DTK uses one Q scale per call. Independent streams preserve the
        # request-local scales, the batch order and the exact MLA algorithm.
        lanes = {1: 1, 2: 1, 4: 1, 8: 4, 12: 4, 16: 4, 32: 4, 6: 2, 24: 4, 48: 4, 64: 4}[width]
        self.streams = [torch.cuda.Stream() for _ in range(lanes - 1)]
        r.phase = Phase(r.dp, False, 8 * width, r.rank)
        r.phase.decode = True
        r.fast_step = r.paged = True
        r.use_hot = r.capture_draft = False
        r.graph_mla = self
        self.projection = Projection(r.rank)
        self.hs_fast = getattr(getattr(r, "hs", None), "fast", False) and width in (16, 32, 48, 64)
        r.hs_fused = self.hs_fast and width in (32, 48, 64) and getattr(r.hs, "wide", False)
        self.projection.hs_tuned = r.hs_fused and getattr(r.hs, "radix", False)
        if self.projection.hs_tuned:
            print(f"GLM54 radix rank={r.rank} rows={width} expert=1321 shared=split", flush=True)
        self.row_mla = None
        # These kernels only depend on the live rows. They do not assume a
        # synthetic prefix, constant attention length or exclusive KV owner.
        paged_mtp = (getattr(r, "native_dp", False) and getattr(r, "mtp", False)
                     and r.hs is None and r.sparse_dp and not r.bench)
        small = width in (4, 8, 12, 16) and (
            paged_mtp or getattr(getattr(r, "hs", None), "dsa10", False))
        if paged_mtp:
            print(f"GLM54 paged MTP3 rank={r.rank} rows={width} "
                  "norm=exact hadamard=paired ep=split kv=fp8", flush=True)
        r.hs_exact = (small or width in (48,64) and r.hs_fused and getattr(r.hs,"dsa10",False))
        if r.hs_exact:
            print(f"GLM54 norm rank={r.rank} rows={width} kernel=hs_exact",flush=True)
        self.projection.hs_small = small
        r.hs_paired = small or r.hs_fused
        self.split_ep = small or self.projection.hs_tuned
        if self.split_ep and not self.streams:
            self.streams.append(torch.cuda.Stream())
        self.early_ep = False  # Shared down follows routed W4A8 after the active-only quantizer.
        if self.split_ep:
            print(f"GLM54 EP rank={r.rank} rows={width} early={self.early_ep} tuned=True", flush=True)
        if ((r.hs_fused or small) and getattr(r, "native_dp", False) and r.sparse_dp
                and r.hs is not None and not r.hs.real and r.hs.compact):
            # Fake 144K history enforces pos >= PREFIX for all live rows.
            # Invalid lanes read an all-zero KV bank in hs_cache._read.
            from .hs_mla_compact import Batch
            self.row_mla = (Batch(width, TOP_K), Batch(width, TOP_K + 128))
        if r.hs_fused:
            print(f"GLM54 tuned rank={r.rank} rows={width} compact={self.row_mla is not None} "
                  f"hadamard=paired score=packed{width // 8} norm={'exact' if r.hs_exact else 'fused'} real={r.hs.real}", flush=True)
        if self.hs_fast:
            print(f"GLM54 fast wave rank={r.rank} rows={width} joint={6 if width == 48 else 4} tile=64 wv=128 shared=aux", flush=True)
        r.verified = set()
        self.permutations = tie_order(x.device)
        self.transport = None
        self.local_live = positions.new_zeros(1, dtype=torch.int32)
        self.kv = StepKV(r.pages, width, x.device)
        self.capacity = r.capacity
        device = x.device
        self.hidden = x.new_empty(width, x.shape[1])
        self.position = positions.new_empty(width)
        self.rows = torch.empty((width, TOP_K), device=device, dtype=torch.long)
        self.write = torch.arange(self.capacity, self.capacity + 8 * width, device=device)
        self.padding = self.write.clone()
        self.blocks = torch.arange((TOP_K + 128) // 64, device=device, dtype=torch.int32)[None]
        self.counter = torch.zeros(1, device=device, dtype=torch.long)
        self.graph = None
        self.calls = 0
        self.seen = set()
        # Last operation so that an earlier scratch allocation cannot leak IPC.
        if width >= 4:
            if paged_mtp or getattr(r, "hs", None) is not None:
                from .hs_ep import SparseIPC as IpcTransport
            else:
                from .ep_ipc_bench import IpcTransport
            if (small or width == 32 or (width in (48,64) and getattr(getattr(r,"hs",None),"dsa10",False))) and getattr(r, "hs", None) is not None:
                if r.hs.over:
                    from .hs_over import Mailbox as IpcTransport
            if width in (6, 24, 32, 48, 64):
                from .hs_ep import WideArena
                self.transport = IpcTransport(WideArena(width), r.expert.group, width)
            else:
                self.transport = IpcTransport(r.graph_libs[width], r.expert.group, width)

    def close(self):
        if self.graph is not None:
            torch.cuda.synchronize()
            self.graph.reset()
            self.graph = None
        if self.transport is not None:
            self.transport.close()
            self.transport = None
        self.runner.graph_mla = None

    def _step(self):
        r = self.runner
        if self.row_mla is None:
            length = (self.position.to(torch.int32) + 1).clamp_max(TOP_K)
            self.meta = []
            for n in (length, length + length.clamp_max(128)):
                schedules = []
                for row in n.split(1):
                    tile, splits = r.flashmla.flash_mla.get_mla_decoding_metadata_dense_fp8(row, 64, 1)
                    schedules.append((row, tile, splits))
                self.meta.append(schedules)
        r.mla_calls = r.mla_windows = 0
        r.write = self.write
        r.read = self.rows
        index_cache = r.index_cache if getattr(r, "sparse_dp", False) else None
        h = r.text(self.hidden, self.position, None, index_cache, phase=r)
        if (r.mla_calls, r.mla_windows) != (106, 28):
            raise RuntimeError("incomplete online graph capture")
        if getattr(r, "native_dp", False):
            if r.sparse_dp or r.mtp:
                torch._assert_async(self.kv.valid.all(), "dense KV exceeds E4M3 range")
            else:
                self.kv.commit_local(self.write)
            return h
        self.kv.commit(r.dp, self.write)
        out = r.phase.collect(h)
        self.counter.add_(1)
        return out

    def mlp(self, h, layer):
        """One FP32 reduction order for every destination rank, as in wire_ep."""
        r = self.runner
        expert = r.expert
        if "packed" not in layer:
            return r.project(r.project(h, layer["gate_up"]), layer["down"], swiglu=True)
        partial, shared = expert_partial(
            expert, h, layer, r.project, self.local_live, self.transport, self.permutations,
            shared_stream=self.streams[0] if self.hs_fast or self.split_ep else None,
            split_shared=self.split_ep,
            early_shared=self.early_ep,
        )
        if shared is None:
            return partial
        received = torch.empty_like(partial)
        dist.all_to_all_single(received, partial, group=expert.group)
        out = torch.empty_like(shared)
        _ordered_sum[(out.numel() // 256,)](received, shared, out, out.numel())
        return out

    def read_kv(self, main, window, slot):
        return self.kv.read(main, window, self.rows, self.position, slot)

    def attention(self, q, packed, main, window, slot, cs):
        mla = self.runner.flashmla
        wk, wv = packed
        if (self.row_mla is not None and self.width in (4, 8, 12, 16, 32, 48, 64)
                and getattr(self.runner.hs, "over", False)):
            from .hs_query import query as fused_query
            query, scales = fused_query(q, wk, cs)
        else:
            query, scales = prepare_query(q, wk, cs)
        kv = self.read_kv(main, window, slot)
        second = window is not None
        def attend(i):
            n, tile, splits = self.meta[int(second)][i]
            q8, sq = query[i:i+1], scales[i:i+1]
            k8 = kv[i].view(torch.float8_e4m3fn).view(-1, 64, 1, 576)
            args = (q8, k8, self.blocks[:, :len(k8)], n, 512, tile, splits)
            return mla.attend(args, sq, main.descale)

        if self.row_mla is not None:
            out = self.row_mla[int(second)](query, kv.view(torch.float8_e4m3fn), scales, main.descale)
        elif self.streams:
            root = torch.cuda.current_stream()
            values = [None] * self.width
            for stream in self.streams:
                stream.wait_stream(root)
            for lane, stream in enumerate([root, *self.streams]):
                with torch.cuda.stream(stream):
                    for i in range(lane, self.width, len(self.streams) + 1):
                        values[i] = attend(i)
            # Join all consumers of q/kv before reusing graph pool memory.
            for stream in self.streams:
                root.wait_stream(stream)
        else:
            values = [attend(i) for i in range(self.width)]
        if self.row_mla is None:
            out = values[0] if self.width == 1 else torch.cat(values)
        if self.hs_fast and not self.runner.verify:
            from .hs_fast import wv_codes
            return wv_codes(out, wv)
        y = q.new_empty((self.width, 64, 256))
        if self.width == 16:
            for src, dst in zip(out.chunk(2), y.chunk(2)):
                torch.bmm(src.transpose(0, 1), wv, out=dst.transpose(0, 1))
        else:
            torch.bmm(out.transpose(0, 1), wv, out=y.transpose(0, 1))
        return y.flatten(1)

    def stage(self, x, positions, table, write, rows):
        size = len(rows)
        begin = self.runner.phase.begin
        local = [min(begin + i, size - 1) for i in range(self.width)]
        index = positions.new_tensor(local, dtype=torch.long)
        self.hidden.copy_(x.index_select(0, index))
        self.position.copy_(positions.index_select(0, index))
        self.local_live.fill_(max(0, min(self.width, size - begin)))
        self.write.copy_(self.padding)
        self.write[:size].copy_(write)
        torch._assert_async(((write >= 0) & (write < self.capacity)).all(),
                            "invalid online Decode write slot")
        torch._assert_async(((self.position >= 0) & (self.position < TOP_K)).all(),
                            "invalid online Decode position")
        logical = torch.arange(TOP_K, device=x.device).clamp_max(self.position[:, None])
        block = self.runner.block
        owners = index.new_tensor([rows[i] for i in local])
        physical = table[owners[:, None], logical // block].long() * block + logical % block
        torch._assert_async(((physical >= 0) & (physical < self.capacity)).all(),
                            "invalid online Decode block table")
        torch._assert_async((physical[:, -1] == self.write.index_select(0, index)).all(),
                            "online Decode slot and block table disagree")
        self.rows.copy_(physical)

    def __call__(self, x, positions, table, write, rows):
        r = self.runner
        size = len(rows)
        self.stage(x, positions, table, write, rows)
        if self.graph is None:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._step()
                # Only warm-up may synchronize or run a reference projection.
                r.verify = False
                self.counter.zero_()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            dist.barrier(group=r.dp)
            torch.cuda.empty_cache()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = self._step()
        self.graph.replay()
        self.calls += 1
        if size not in self.seen or self.calls % 64 == 0:
            self.seen.add(size)
            # The scheduler supplies the same live size and call order on all
            # workers. Vote only at these checkpoints, before any rank raises.
            group = self.transport.group if self.transport is not None else r.dp
            ranks = dist.get_world_size(group)
            status = torch.where(self.counter == self.calls, ranks, dist.get_rank(group))
            dist.all_reduce(status, op=dist.ReduceOp.MIN, group=group)
            failed = status.item()
            if failed != ranks:
                raise ReplayCounterError(
                    f"online graph replay counter mismatch on rank {failed} "
                    f"width={self.width} expected={self.calls}"
                )
            print(f"rank={r.rank} GLM54 online CUDAGraph replay={self.calls} live={size} "
                  f"width={self.width} FlashMLA=106 swa=28", flush=True)
        return self.output[:size]


class PromptGraph:
    """Capture a single recurring whole-prompt shape. Other lengths stay eager."""

    def __init__(self, runner, x, local_pos):
        r = self.runner = copy.copy(runner)
        self.n = len(x)
        self.x = torch.empty_like(x)
        self.pos = torch.empty_like(local_pos)
        r.write = torch.empty_like(runner.write)
        r.read = torch.empty_like(runner.read)
        r.window = r.read[r.window_start:r.end]
        self.graph = None
        self.calls = 0

    def _step(self):
        r = self.runner
        h = r.text(r.phase.shard(self.x), self.pos, None, None, phase=r)
        return r.phase.collect(h)

    def __call__(self, runner, x, pos):
        r = self.runner
        self.x.copy_(x)
        self.pos.copy_(pos)
        r.write.copy_(runner.write)
        r.read.copy_(runner.read)
        if self.graph is None:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self._step()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            dist.barrier(group=r.cp)
            torch.cuda.empty_cache()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = self._step()
        self.graph.replay()
        self.calls += 1
        if self.calls == 1 or self.calls % 32 == 0:
            print(f"rank={r.rank} GLM54 prompt graph length={self.n} replay={self.calls}", flush=True)
        return self.output
