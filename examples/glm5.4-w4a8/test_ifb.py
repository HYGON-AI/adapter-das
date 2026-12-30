# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for GLM54 mixed scheduling, cache translation and MTP."""
import json
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from hcu_adapter.features.glm54 import ifb_config as cfg
from hcu_adapter.features.glm54.ifb_pages import causal, gather_rows, page_ids, request_rows, window_ids


class IFBPlanTest(unittest.TestCase):
    def test_loop_and_shared_indices(self):
        plan = cfg.slot_plan(["full" if i in (0, 26, 49, 57) else "shared" for i in range(78)])
        self.assertEqual(len(plan), 106)
        self.assertEqual(sum(i != s for i, (_, s, _) in enumerate(plan)), 28)
        self.assertEqual(plan[54], (26, 26, 26))
        self.assertEqual(plan[81], (53, 53, 49))
        self.assertEqual(plan[82], (54, 82, 49))
        self.assertEqual(plan[-1], (77, 105, 85))
        for bad in (["full"] * 77, ["shared"] * 78, ["full"] * 77 + ["invalid"]):
            with self.assertRaises(ValueError):
                cfg.slot_plan(bad)

    def test_draft_is_an_independent_config(self):
        from hcu_adapter.features.glm54.plugin import GlmLoopConfig
        original = GlmLoopConfig(text_config={"num_nextn_predict_layers": 1})
        draft = cfg.draft_config(original)
        self.assertEqual(original.num_hidden_layers, 106)
        self.assertEqual((draft.num_hidden_layers, draft.n_predict), (78, 1))
        self.assertEqual(draft.architectures, [cfg.DRAFT_ARCH])
        with self.assertRaises(ValueError):
            cfg.draft_config(GlmLoopConfig())
        spec = NS(method="mtp", num_speculative_tokens=3, draft_load_config=None,
                  draft_model_config=NS(hf_config=draft))
        cfg.check_spec(spec)
        for change in (dict(num_speculative_tokens=2), dict(method="draft_model"),
                       dict(draft_load_config=object())):
            with self.assertRaises(ValueError):
                cfg.check_spec(NS(**(vars(spec) | change)))

    def test_mixed_batch_single_traversal(self):
        from hcu_adapter.features.glm54.ifb import HIDDEN, IFBStack
        plan = cfg.slot_plan(["full" if i % 2 == 0 else "shared" for i in range(78)])
        state = NS(plan=plan, names=list(map(str, range(106))), norm=torch.ones(HIDDEN),
                   gates=[(torch.zeros(1, HIDDEN), None)] * 2)
        visited = []
        positions = torch.tensor([203, 204, 205, 206, 0, 1, 2, 3, 4, 513, 0])

        def attention(x, pos, selected, name, out, rows):
            slot = int(name)
            visited.append(slot)
            self.assertIs(pos, positions)
            self.assertEqual(len(x), len(pos))
            owner = plan[slot][2]
            if owner != slot:
                self.assertEqual(selected[0, 0], owner)
                self.assertIsNone(rows)
            else:
                rows.fill_(slot)
            out.copy_(x)

        with (patch.object(torch.ops.vllm, "glm54_ifb_attention", attention),
              patch.object(torch.ops.vllm, "glm54_ifb_experts", side_effect=lambda x, name: x) as moe):
            IFBStack.forward(state, torch.ones(len(positions), HIDDEN), positions)
        self.assertEqual(visited, list(range(106)))
        self.assertEqual(moe.call_count, 106)

    def test_config_scope(self):
        cc = NS(_attention_ops=["core"], splitting_ops=None, cudagraph_capture_sizes=None, max_cudagraph_capture_size=None)
        config = NS(lora_config=None, speculative_config=None, compilation_config=cc,
                    parallel_config=NS(use_ubatching=False),
                    kv_transfer_config=None, cache_config=NS(kv_offloading_size=None),
                    model_config=NS(enforce_eager=False), scheduler_config=NS(max_num_batched_tokens=64))
        with self.assertRaises(ValueError):
            cfg.configure(config, "pcp")
        from vllm.config.parallel import ParallelConfig

        class Parallel:
            use_ubatching = ParallelConfig.use_ubatching

        for dbo, size in ((True, 0), (False, 2)):
            pc = Parallel()
            pc.enable_dbo, pc.ubatch_size = dbo, size
            with self.assertRaisesRegex(ValueError, "DBO"):
                cfg.configure(NS(**(vars(config) | dict(parallel_config=pc))), "dp")
        for change in (dict(kv_transfer_config=object()), dict(cache_config=NS(kv_offloading_size=1))):
            with self.assertRaisesRegex(ValueError, "DSA index"):
                cfg.configure(NS(**(vars(config) | change)), "dp")
        cfg.configure(config, "dp")
        self.assertEqual(cc.splitting_ops, ["core", cfg.SPLIT_OP])
        self.assertEqual(max(cc.cudagraph_capture_sizes), 64)
        cc.splitting_ops = []
        with self.assertRaises(ValueError):
            cfg.configure(config, "dp")


class IFBChatTest(unittest.TestCase):
    def test_template_controls_only_new_assistant_turn(self):
        from jinja2 import Template
        from hcu_adapter.features.glm54.ifb_chat import generation_template
        stock = "{% if add_generation_prompt %}<|assistant|>{{- '<think>' -}}{% endif %}"
        template = Template(generation_template(stock))
        self.assertEqual(template.render(add_generation_prompt=True), "<|assistant|><think>")
        self.assertEqual(template.render(add_generation_prompt=True, enable_thinking=True),
                         "<|assistant|><think>")
        self.assertEqual(template.render(add_generation_prompt=True, enable_thinking=False),
                         "<|assistant|><think></think>")
        self.assertEqual(template.render(add_generation_prompt=False, enable_thinking=False), "")
        self.assertEqual(generation_template(None), None)
        other = "{{ enable_thinking }}" + stock
        self.assertEqual(generation_template(other), other)


class IFBPagesTest(unittest.TestCase):
    def test_decode_verification_prompt_and_padding(self):
        starts = torch.tensor([0, 1, 1, 5, 8], dtype=torch.int32)
        slots = torch.tensor([7, 8, 9, 10, 11, 20, 21, 22, -1, -1])
        self.assertEqual(request_rows(starts, slots).tolist(), [0, 2, 2, 2, 2, 3, 3, 3, 0, 0])

    def test_no_future_or_inter_request_reads(self):
        tables = torch.tensor([[3, 8], [2, 5], [2, 5]], dtype=torch.int32)
        ids = page_ids(tables, 2, causal(torch.tensor([3, 0, 2]), 6))
        self.assertEqual(ids.tolist(), [[6, 7, 16, 17, -1, -1], [4, -1, -1, -1, -1, -1],
                                        [4, 5, 10, -1, -1, -1]])
        bank = torch.arange(18)[:, None]
        self.assertEqual(gather_rows(bank, ids)[2, :, 0].tolist(), [4, 5, 10, 0, 0, 0])

    def test_shared_logical_indices_independent_page_groups(self):
        shared = causal(torch.tensor([2]), 4)
        left = page_ids(torch.tensor([[4, 3]]), 2, shared)
        right = page_ids(torch.tensor([[5, 8]]), 2, shared)
        self.assertEqual(left.tolist(), [[8, 9, 6, -1]])
        self.assertEqual(right.tolist(), [[10, 11, 16, -1]])

    def test_one_layer_schedule_preserves_global_row_order(self):
        from vllm.config import CUDAGraphMode
        from hcu_adapter.features.glm54.ifb_kernels import layout
        from hcu_adapter.features.glm54.ifb_runner import segments
        batch = NS(req_ids=["v", "p", "d", "t"], num_computed_tokens_cpu=[99, 0, 126, 880],
                   num_prompt_tokens=[99, 17, 120, 884])
        parts = segments(batch, [4, 17, 1, 4], {"v": [1, 2, 3]})
        self.assertEqual(parts[0], (99, 0, 1, 3))
        ctx = NS(cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
                 additional_kwargs={"glm54_segments": parts})
        prompts, decode = layout(ctx, "cpu", 16)
        self.assertEqual(decode.tolist(), [0, 1, 2, 3, 21])
        self.assertEqual(prompts, [(slice(4, 21), 0, 0),
                                   (slice(22, 26), 880, 0)])
        ctx.cudagraph_runtime_mode = CUDAGraphMode.FULL
        self.assertEqual(layout(ctx, "cpu", 16), ((), slice(None)))

    def test_prompt_tails_before_and_after_graph_dispatch(self):
        from vllm.config import CUDAGraphMode
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner
        from hcu_adapter.features.glm54.ifb_runner import IFBRunnerMixin, segments
        from hcu_adapter.features.glm54.ifb_kernels import layout

        class Runner(IFBRunnerMixin, GPUModelRunner):
            pass

        runner = Runner.__new__(Runner)
        for step in (1, 4):
            shape = dict(num_tokens=step, max_num_scheduled_tokens=step,
                         uniform_decode_query_len=step, num_reqs=1)
            batch = NS(req_ids=["r"], num_computed_tokens_cpu=[880], num_prompt_tokens=[880])
            runner._segments = segments(batch, [step], {"r": [0] * (step - 1)})
            self.assertTrue(runner._is_uniform_decode(**shape))
            batch.num_prompt_tokens = [880 + step]
            runner._segments = segments(batch, [step], {})
            self.assertFalse(runner._is_uniform_decode(**shape))
            self.assertTrue(runner._is_uniform_decode(**shape, force_uniform_decode=True))

        for n in range(1, 6):
            for start in (768, 879, 880, 880 + n - 1):
                batch = NS(req_ids=["r"], num_computed_tokens_cpu=[start], num_prompt_tokens=[880 + n])
                parts = segments(batch, [880 + n - start], {})
                ctx = NS(cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
                         additional_kwargs={"glm54_segments": parts})
                prompts, decode = layout(ctx, "cpu", 16)
                self.assertEqual(decode.numel(), 0)
                seen = [(i, first + i - span.start) for span, first, _ in prompts
                        for i in range(span.start, span.stop)]
                self.assertEqual(seen, list(enumerate(range(start, 880 + n))))

    def test_missing_metadata_rejects_live_tokens(self):
        from vllm.config import CUDAGraphMode
        from hcu_adapter.features.glm54.ifb_kernels import layout
        for mode in (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE):
            ctx = NS(cudagraph_runtime_mode=mode, additional_kwargs={},
                     slot_mapping={"layer": torch.tensor([4, 5, 6, 7])})
            with self.assertRaisesRegex(RuntimeError, "segments"):
                layout(ctx, "cpu", 16)
            ctx.slot_mapping["layer"].fill_(-1)
            self.assertEqual(layout(ctx, "cpu", 16)[1].numel(), 0)

    def test_first_window_split_has_absolute_boundary(self):
        from vllm.config import CUDAGraphMode
        from hcu_adapter.features.glm54.ifb_kernels import layout
        from hcu_adapter.features.glm54.ifb_runner import Segment
        for start in (0, 96, 112, 127, 128, 129):
            part = Segment(start, 132 - start, 0, 0)
            ctx = NS(cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
                     additional_kwargs={"glm54_segments": (part,)})
            groups, decode = layout(ctx, "cpu", 16)
            self.assertEqual(decode.numel(), 0)
            self.assertEqual(groups[-1][1], max(128, start))
            self.assertEqual(len(groups), 1 + int(start < 128))
            self.assertEqual(sum(sl.stop - sl.start for sl, _, _ in groups), 132 - start)

    def test_misaligned_long_prompt_is_one_segment(self):
        from vllm.config import CUDAGraphMode
        from hcu_adapter.features.glm54.ifb_kernels import layout
        from hcu_adapter.features.glm54.ifb_runner import Segment
        ctx = NS(cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
                 additional_kwargs={"glm54_segments": (Segment(2520, 256, 0, 0),)})
        self.assertEqual(layout(ctx, "cpu", 16)[0], [(slice(0, 256), 2520, 8)])

    def test_ifb_target_uses_ordered_ep_for_slot_zero(self):
        from hcu_adapter.features.glm54 import ifb_attention, online_ops
        from hcu_vllm_das.parallel.glm54_decode import moe

        h = torch.ones(2, 6144, dtype=torch.bfloat16)
        expert = NS(group=None, rank=0, e=33, route=lambda x, _: (
            torch.arange(8).expand(len(x), -1), torch.ones(len(x), 8)))
        layer = dict(packed=None, gate_up=None, down=None, post=None)
        state = NS(slot=0, expert=expert, weights=layer)
        ctx = NS(no_compile_layers={"target": NS(ifb=state)}, dp_metadata=None)

        def gather(out, x, group):
            out.copy_(x.repeat(8, 1))

        def exchange(out, partial, group, async_op):
            self.assertTrue(async_op)
            self.assertEqual(partial.shape, (16, 6144))
            self.assertEqual(partial.dtype, torch.float32)
            return NS(wait=lambda: out.copy_(partial))

        with (patch.object(ifb_attention, "get_forward_context", return_value=ctx),
              patch.object(ifb_attention, "project", side_effect=lambda x, *a, **kw: x),
              patch.object(moe, "local_moe", side_effect=lambda x, *a: x),
              patch("torch.distributed.all_gather_into_tensor", gather),
              patch("torch.distributed.all_to_all_single", exchange),
              patch.object(online_ops, "ordered_sum", return_value=h) as combine):
            self.assertTrue(torch.equal(ifb_attention.experts(h, "target"), h + h))
            received, shared = combine.call_args.args
            self.assertTrue(torch.equal(received, shared.float().repeat(8, 1)))

    def test_padded_ep_rows_not_sent_to_experts(self):
        from hcu_adapter.features.glm54.online_ops import prompt_mlp
        from hcu_vllm_das.parallel.glm54_decode import moe

        expert = NS(group=None, rank=0, e=33, route=lambda x, _: (
            torch.arange(8).expand(len(x), -1), torch.ones(len(x), 8)))
        layer = dict(packed=None, gate_up=None, down=None)
        x = torch.ones(2, 6144)
        x[1].zero_()
        def gather(out, h, group):
            out.copy_(h.repeat(8, 1))
        def local(rows, ids, *args):
            self.assertTrue((ids[1::2] == -1).all())
            self.assertTrue((ids[::2] == torch.arange(8)).all())
            return rows
        with (patch("torch.distributed.all_gather_into_tensor", gather),
              patch("torch.distributed.reduce_scatter_tensor"),
              patch.object(moe, "local_moe", local)):
            prompt_mlp(expert, x, layer, 16, lambda t, *a, **kw: t, skip_zero=True)

    def test_prompt_bank_indices_are_causal(self):
        from hcu_adapter.features.glm54.ifb_kernels import prompt_attention
        from flash_mla import flash_mla_interface

        def fake(query, keys, ids, scale, d_v):
            # Keep only metadata, no FlashMLA device call in the CPU suite.
            seen.append((keys[:, 0, 0], ids[:, 0]))
            return query[..., :512], None, None

        class Bank:
            def __init__(self, offset):
                self.offset = offset

            def index_select(self, dim, rows):
                return (rows + self.offset)[:, None].expand(-1, 576)

        q = torch.ones(4, 1, 256)
        cs = (torch.ones(4, 1, 32), torch.zeros(4, 1, 32))
        w = {"absorbed_kb": (torch.zeros(1, 192, 512), torch.zeros(1, 512, 256))}
        for first in (0, 126, 2046, 16392):
            pos = torch.arange(first, first + len(q))
            selected = causal(pos, 2048)
            seen = []
            with patch.object(flash_mla_interface, "flash_mla_sparse_fwd", fake):
                prompt_attention(q, cs, w, Bank(0), Bank(100000), first, selected)
            keys, ids = seen[0]
            for t, row in zip(pos.tolist(), ids):
                active = row[row >= 0].long()
                main = list(range(min(t + 1, 2048)))
                extra = [i + 100000 for i in range(max(0, t - 127), t + 1)]
                self.assertEqual(keys[active].tolist(), main + extra)

    def test_dynamic_dsa_length(self):
        from hcu_adapter.features.glm54.dp_sparse import _scores
        self.assertNotIn(_scores.arg_names.index("N"), _scores.constexprs)

    def test_greedy_rank_check(self):
        from check_ifb import check_rank_consistency

        def reply(ids, text="ok"):
            choice = dict(token_ids=ids, text=text, finish_reason="length")
            return NS(raise_for_status=lambda: None, json=lambda: dict(choices=[choice]))

        good = reply(list(range(16)))
        with patch("check_ifb.requests.post", return_value=good) as post:
            check_rank_consistency("")
            self.assertEqual([c.kwargs["headers"]["X-Data-Parallel-Rank"] for c in post.call_args_list],
                             list("01234567"))
            self.assertTrue(all(c.kwargs["json"]["return_token_ids"] and
                                not c.kwargs["json"]["skip_special_tokens"] for c in post.call_args_list))
        for bad in (reply([1] * 16), reply([]), reply(list(range(16)), "[gMASK]")):
            with patch("check_ifb.requests.post", side_effect=[good] * 5 + [bad]):
                with self.assertRaisesRegex(AssertionError, "rank 5"):
                    check_rank_consistency("")

    def test_chat_rejects_partial_or_incorrect_answers(self):
        from check_ifb import check_chat
        for stream in (False, True):
            for text, finish in (("145", "stop"), ("45", "length"), ("45", None), (" 45 ", "stop")):
                msg = dict(reasoning="calculation", content=text)
                obj = dict(choices=[dict(message=msg, delta=msg, finish_reason=finish)])
                response = NS(raise_for_status=lambda: None, json=lambda: obj,
                              text="data: " + json.dumps(obj) + "\n\ndata: [DONE]\n")
                with patch("check_ifb.requests.post", return_value=response):
                    if text.strip() == "45" and finish == "stop":
                        check_chat("", stream, False)
                    else:
                        with self.assertRaises(AssertionError):
                            check_chat("", stream, False)

    def test_logical_page_uses_bank_stride_and_block_order(self):
        from hcu_adapter.features.glm54.ifb_kernels import LogicalPage
        raw = torch.arange(16).float().to(torch.float8_e4m3fn).view(torch.uint8)
        bank = raw[:, None].expand(16, 640).contiguous()[:, :576]
        page = LogicalPage(bank, torch.tensor([2, 1, 0]), 4)
        values = page.index_select(0, torch.tensor([0, 3, 7, 10]))
        self.assertEqual(values[:, 0].tolist(), [8, 11, 7, 2])

    def test_window_tracks_position_not_topk(self):
        table = torch.arange(200, 0, -1, dtype=torch.int32).expand(4, -1)
        positions = torch.tensor([0, 127, 128, 2513])
        rows = window_ids(table, 16, positions, torch.arange(cfg.WINDOW))
        for pos, physical in zip(positions.tolist(), rows.tolist()):
            for delta, row in enumerate(physical):
                t = min(pos, max(0, pos + 1 - cfg.WINDOW) + delta)
                self.assertEqual(row, 16 * (200 - t // 16) + t % 16)


if __name__ == "__main__":
    unittest.main()
