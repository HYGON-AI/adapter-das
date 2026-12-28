# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for GLM54 mixed scheduling, cache translation and MTP."""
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
                    model_config=NS(enforce_eager=False), scheduler_config=NS(max_num_batched_tokens=64))
        with self.assertRaises(ValueError):
            cfg.configure(config, "pcp")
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
        ctx = NS(cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE)
        meta = NS(query_start_loc=torch.tensor([0, 4, 21, 22, 38, 38]))
        pos = torch.tensor([99, 100, 101, 102, *range(17), 126, *range(16), 0, 0])
        slots = torch.tensor([*range(38), -1, -1])
        prompts, decode = layout(ctx, meta, pos, slots, 16)
        self.assertEqual(decode.tolist(), [0, 1, 2, 3, 20, 21])
        self.assertEqual(prompts, [(slice(4, 20), 0, 0), (slice(22, 38), 0, 0)])
        ctx.cudagraph_runtime_mode = CUDAGraphMode.FULL
        self.assertEqual(layout(ctx, None, None, None, 16), ((), slice(None)))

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
