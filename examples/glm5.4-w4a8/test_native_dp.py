# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for native DP8, run in the vLLM 0.33 environment."""
import os
import unittest
from dataclasses import make_dataclass, replace
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hcu_adapter.features.glm54 import dp_sparse, native_dp
from hcu_adapter.features.glm54.ipc_loader import GlmIpcLoader, producer_key, serving_mode
from hcu_adapter.features.glm54.native_dp import LocalBucket, PromptLayout, prompt_batches, prompt_waves


class ServingDefaultsTest(unittest.TestCase):
    def test_checkpoint_limit_keeps_ipc_rope_identity(self):
        from vllm.config.model import _get_and_verify_max_len
        from vllm.model_executor.model_loader.weight_cache.protocol import hash_rope_parameters
        from hcu_adapter.features.glm54.plugin import GlmLoopConfig

        cfg = GlmLoopConfig(text_config={"max_position_embeddings": 148480})
        self.assertEqual(cfg.model_max_length, 148480)
        self.assertEqual(cfg.max_position_embeddings, 8192)
        self.assertEqual(hash_rope_parameters(SimpleNamespace(hf_text_config=cfg)),
                         hash_rope_parameters(SimpleNamespace(hf_text_config=GlmLoopConfig())))
        arch = SimpleNamespace(derived_max_model_len_and_key=(8192, "max_position_embeddings"))
        with patch.dict(os.environ, {}, clear=True):
            for limit in (147457, 148480):
                self.assertEqual(_get_and_verify_max_len(cfg, arch, None, limit, False, None), limit)
            with self.assertRaisesRegex(ValueError, "148481"):
                _get_and_verify_max_len(cfg, arch, None, 148481, False, None)
            self.assertNotIn("VLLM_ALLOW_LONG_MAX_MODEL_LEN", os.environ)
        for bad in (0, -1, True, "1048576"):
            with self.subTest(limit=bad), self.assertRaises(ValueError):
                GlmLoopConfig(text_config={"max_position_embeddings": bad})

    @staticmethod
    def config(cp, dp, loader="glm54_ipc"):
        from vllm.config import VllmConfig

        class Config:
            use_v2_model_runner = VllmConfig.use_v2_model_runner
            attention_config = SimpleNamespace(hisparse_config=None)
            model_config = SimpleNamespace(max_model_len=147457, enforce_eager=False)
            cache_config = SimpleNamespace(kv_cache_memory_bytes=None)
            scheduler_config = SimpleNamespace(async_scheduling=None, scheduler_cls=None, max_num_seqs=16)
            compilation_config = SimpleNamespace(mode=None, cudagraph_mode=None,
                                                 cudagraph_capture_sizes=None, max_cudagraph_capture_size=None)
            load_config = SimpleNamespace(load_format=loader)
            parallel_config = SimpleNamespace(
                prefill_context_parallel_size=cp, data_parallel_size=dp,
                enable_expert_parallel=True, tensor_parallel_size=1, pipeline_parallel_size=1,
                enable_eplb=False, decode_context_parallel_size=1)

        return Config()

    def test_automatic_runner_and_lightop(self):
        from hcu_adapter.features.glm54.plugin import GlmServingConfig
        for cp, dp in ((8, 1), (1, 8)):
            with self.subTest(cp=cp, dp=dp), patch.dict(os.environ, {}, clear=True):
                cfg = self.config(cp, dp)
                GlmServingConfig.verify_and_update_config(cfg)
                self.assertEqual(cfg.use_v2_model_runner, cp == 8)
                self.assertEqual(os.environ["LIGHTOP_MQA_LOGITS_BETA"], "1")
                self.assertNotIn("VLLM_ALLOW_LONG_MAX_MODEL_LEN", os.environ)
                GlmServingConfig.verify_and_update_config(cfg)

    def test_ipc_requires_local_kv(self):
        from hcu_adapter.features.glm54.plugin import GlmServingConfig

        bench = SimpleNamespace(kv_connector="Glm54DecodeBenchConnector",
                                kv_connector_module_path="hcu_adapter.features.glm54.decode_bench")
        for cp, dp in ((8, 1), (1, 8)):
            for transfer in (SimpleNamespace(kv_connector="NixlConnector"),
                             SimpleNamespace(kv_connector="DecodeBenchConnector"),
                             SimpleNamespace(kv_connector=bench.kv_connector,
                                             kv_connector_module_path="other")):
                cfg = self.config(cp, dp)
                cfg.kv_transfer_config = transfer
                with self.subTest(cp=cp, transfer=transfer), self.assertRaisesRegex(ValueError, "DSA index"):
                    GlmServingConfig.verify_and_update_config(cfg)
            for transfer in (None, bench):
                cfg = self.config(cp, dp)
                cfg.kv_transfer_config = transfer
                cfg.cache_config.kv_offloading_size = 1
                with self.assertRaisesRegex(ValueError, "offload"):
                    GlmServingConfig.verify_and_update_config(cfg)
        cfg = self.config(8, 1)
        cfg.kv_transfer_config = bench
        with self.assertRaisesRegex(ValueError, "zero-history DP"):
            GlmServingConfig.verify_and_update_config(cfg)
        with patch.dict(os.environ, {}, clear=True):
            cfg = self.config(1, 8)
            cfg.kv_transfer_config = bench
            cfg.cache_config.enable_prefix_caching = False
            GlmServingConfig.verify_and_update_config(cfg)
            self.assertIsNone(getattr(cfg, "speculative_config", None))

    def test_paged_mtp_checks_exact_kernel_before_capture(self):
        from hcu_adapter.features.glm54.ifb_config import DRAFT_ARCH
        from hcu_adapter.features.glm54.plugin import GlmServingConfig

        cfg = self.config(1, 8)
        cfg.lora_config = None
        cfg.model_config.model = "."
        cfg.model_config.dtype = torch.bfloat16
        cfg.parallel_config.use_ubatching = False
        cfg.cache_config.cache_dtype = "auto"
        cfg.scheduler_config.max_num_seqs = 4
        cfg.compilation_config.cudagraph_num_of_warmups = 1
        draft = SimpleNamespace(hf_config=SimpleNamespace(architectures=[DRAFT_ARCH]))
        cfg.speculative_config = SimpleNamespace(method="mtp", num_speculative_tokens=3,
                                                 draft_load_config=None, draft_model_config=draft)
        with (patch.dict(os.environ, {}, clear=True),
              patch("pathlib.Path.read_text", return_value='{"text_config":{"max_position_embeddings":148480}}'),
              patch("hcu_adapter.features.glm54.runtime.load_kernel") as load):
            cfg.model_config.max_model_len = 2048
            GlmServingConfig.verify_and_update_config(cfg)
            self.assertEqual(native_dp.check(cfg), (4, 8, 12, 16))
            load.assert_not_called()
            cfg.model_config.max_model_len = 2049
            native_dp.check(cfg)
            load.assert_called_once_with("hs_exact")

    def test_legacy_plugin_imports_dp_and_ifb(self):
        # A clean interpreter prevents already imported DP modules from masking
        # a module-level dependency on the new GLM54 kernel loader.
        import subprocess
        import sys

        subprocess.run([sys.executable, "-c", """
from hcu_vllm_das.parallel import glm54_decode
vars(glm54_decode).pop("load_kernel", None)
from hcu_adapter.features.glm54 import native_dp, ifb, runtime
try:
    runtime.load_kernel("hs_exact")
except RuntimeError as exc:
    assert "Upgrade hcu-vllm-das-plugin" in str(exc) and "hs_exact" in str(exc)
else:
    raise AssertionError("accepted a plugin without load_kernel")
"""], check=True)

    def test_phase_defaults_and_graph_buckets(self):
        from vllm.config import CompilationMode, CUDAGraphMode
        from hcu_adapter.features.glm54.plugin import GlmServingConfig

        with patch.dict(os.environ, {}, clear=True):
            cfg = self.config(8, 1)
            GlmServingConfig.verify_and_update_config(cfg)
            self.assertTrue(cfg.model_config.enforce_eager)
            self.assertIs(cfg.scheduler_config.async_scheduling, False)
            self.assertTrue(cfg.scheduler_config.scheduler_cls.endswith(".PrefixScheduler"))
            self.assertEqual(cfg.cache_config.kv_cache_memory_bytes, 12365332480)
            self.assertEqual(os.environ["GPU_MAX_HW_QUEUES"], "8")
            self.assertEqual(os.environ["VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS"], "3600")
            self.assertNotIn("HIP_GRAPH_ACCUMULATE_DISPATCH", os.environ)
        for width in (1, 2, 4, 8, 12, 16):
            with patch.dict(os.environ, {}, clear=True):
                cfg = self.config(1, 8)
                cfg.scheduler_config.max_num_seqs = width
                GlmServingConfig.verify_and_update_config(cfg)
                self.assertIs(cfg.scheduler_config.async_scheduling, False)
                self.assertIsNone(cfg.scheduler_config.scheduler_cls)
                self.assertEqual(cfg.cache_config.kv_cache_memory_bytes, 11274289152)
                self.assertEqual(os.environ["HIP_GRAPH_ACCUMULATE_DISPATCH"], "0")
                self.assertEqual(os.environ["VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS"], "1800")
                self.assertNotIn("GPU_MAX_HW_QUEUES", os.environ)
                cc = cfg.compilation_config
                self.assertEqual(cc.mode, CompilationMode.NONE)
                self.assertEqual(cc.cudagraph_mode, CUDAGraphMode.FULL_DECODE_ONLY)
                self.assertEqual(cc.cudagraph_capture_sizes, [n for n in (1, 2, 4, 8, 12, 16) if n <= width])

    def test_keep_overrides_and_ifb_scheduling(self):
        from vllm.config import CUDAGraphMode
        from hcu_adapter.features.glm54.serving import configure_serving

        with patch.dict(os.environ, {}, clear=True):
            cfg = self.config(1, 8, "glm54_ifb")
            configure_serving(cfg, pcp=False, ifb=True)
            self.assertIsNone(cfg.scheduler_config.async_scheduling)
            self.assertIsNone(cfg.compilation_config.cudagraph_mode)
            self.assertIsNone(cfg.compilation_config.cudagraph_capture_sizes)
            self.assertEqual(cfg.cache_config.kv_cache_memory_bytes, 8 << 30)
            self.assertNotIn("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", os.environ)
        for pcp, ifb in ((True, False), (False, False), (False, True)):
            env = dict(VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="600", GPU_MAX_HW_QUEUES="4",
                       HIP_GRAPH_ACCUMULATE_DISPATCH="1")
            with patch.dict(os.environ, env, clear=True):
                cfg = self.config(8, 1) if pcp else self.config(1, 8)
                cfg.cache_config.kv_cache_memory_bytes = 6 << 30
                cfg.scheduler_config.scheduler_cls = "custom"
                cfg.scheduler_config.async_scheduling = True
                cfg.compilation_config.cudagraph_capture_sizes = [1, 4, 16]
                cfg.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
                configure_serving(cfg, pcp=pcp, ifb=ifb)
                self.assertEqual(dict(os.environ), env)
                self.assertEqual(cfg.cache_config.kv_cache_memory_bytes, 6 << 30)
                self.assertEqual(cfg.scheduler_config.scheduler_cls, "custom")
                self.assertTrue(cfg.scheduler_config.async_scheduling)
                self.assertEqual(cfg.compilation_config.cudagraph_capture_sizes, [1, 4, 16])
                self.assertEqual(cfg.compilation_config.cudagraph_mode, CUDAGraphMode.NONE)

    def test_c4_budget_is_step_local(self):
        from hcu_adapter.features.glm54.pcp_scheduler import PrefixScheduler, Scheduler

        obj = PrefixScheduler.__new__(PrefixScheduler)
        obj.max_num_scheduled_tokens = 65536
        with patch.object(Scheduler, "schedule", side_effect=lambda: obj.max_num_scheduled_tokens):
            for length, expected in ((131072, 65536), (147456, 49152), (147455, 65536)):
                obj.requests = {0: SimpleNamespace(num_prompt_tokens=length)}
                self.assertEqual(obj.schedule(), expected)
            obj.requests[1] = SimpleNamespace(num_prompt_tokens=147456)
            self.assertEqual(obj.schedule(), 49152)
            obj.max_num_scheduled_tokens = 32768
            self.assertEqual(obj.schedule(), 32768)
        obj.max_num_scheduled_tokens = 65536
        with patch.object(Scheduler, "schedule", side_effect=RuntimeError("injected")):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                obj.schedule()
        self.assertEqual(obj.max_num_scheduled_tokens, 65536)

    def test_wrong_runner_and_explicit_lightop(self):
        from hcu_adapter.features.glm54.plugin import GlmServingConfig
        for cp, dp in ((8, 1), (1, 8)):
            with self.subTest(cp=cp, dp=dp), patch.dict(os.environ, {}, clear=True):
                os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1" if dp == 8 else "0"
                with self.assertRaisesRegex(ValueError, "VLLM_USE_V2_MODEL_RUNNER"):
                    GlmServingConfig.verify_and_update_config(self.config(cp, dp))
                self.assertNotIn("LIGHTOP_MQA_LOGITS_BETA", os.environ)
                del os.environ["VLLM_USE_V2_MODEL_RUNNER"]
                os.environ["LIGHTOP_MQA_LOGITS_BETA"] = "0"
                GlmServingConfig.verify_and_update_config(self.config(cp, dp))
                self.assertEqual(os.environ["LIGHTOP_MQA_LOGITS_BETA"], "0")

    def test_preload_and_invalid_topology_do_not_change_environment(self):
        from hcu_adapter.features.glm54.plugin import GlmServingConfig
        with patch.dict(os.environ, {}, clear=True):
            for loader in ("auto", "ipc_cache"):
                GlmServingConfig.verify_and_update_config(self.config(1, 1, loader))
            with self.assertRaisesRegex(ValueError, "CP8EP8 or DP8EP8"):
                GlmServingConfig.verify_and_update_config(self.config(8, 8))
            self.assertNotIn("VLLM_USE_V2_MODEL_RUNNER", os.environ)
            self.assertNotIn("LIGHTOP_MQA_LOGITS_BETA", os.environ)


class NativeDPTest(unittest.TestCase):
    def test_ipc_only(self):
        for opts in (None, {}, {"fallback": False}):
            loader = GlmIpcLoader(SimpleNamespace(model_loader_extra_config=opts))
            self.assertFalse(loader.fallback)
        with self.assertRaises(ValueError):
            GlmIpcLoader(SimpleNamespace(model_loader_extra_config={"fallback": True}))

        for opt in ({"mode": "copy"}, {"is_draft": True}):
            with self.assertRaises(ValueError):
                GlmIpcLoader(SimpleNamespace(model_loader_extra_config=opt))

    def test_unified_ipc_topology(self):
        from vllm.distributed import parallel_state
        from vllm.model_executor.model_loader.weight_cache.ipc_loader import IpcModelLoader
        pc = SimpleNamespace(enable_expert_parallel=True, tensor_parallel_size=1, pipeline_parallel_size=1,
                             enable_eplb=False, decode_context_parallel_size=1)
        cfg = SimpleNamespace(parallel_config=pc, speculative_config=None)
        group = SimpleNamespace(world_size=8, rank_in_group=3)
        for cp, dp, want in ((8, 1, "pcp"), (1, 8, "dp"), (8, 8, None), (1, 1, None), (4, 2, None)):
            pc.prefill_context_parallel_size, pc.data_parallel_size = cp, dp
            loader = GlmIpcLoader(SimpleNamespace(model_loader_extra_config=None, load_format="glm54_ipc"))
            with (self.subTest(cp=cp, dp=dp), patch.dict(os.environ, {"GLM54_PCP": "1"}, clear=True),
                  patch.object(parallel_state, "get_pcp_group", return_value=group) as get_cp,
                  patch.object(parallel_state, "get_dp_group", return_value=group) as get_dp,
                  patch.object(IpcModelLoader, "load_model") as load):
                if want is None:
                    with self.assertRaises(ValueError):
                        loader.load_model(cfg, None)
                    load.assert_not_called()
                    continue
                self.assertEqual(serving_mode(pc), want)
                loader.load_model(cfg, None)
                self.assertEqual((get_cp.call_count, get_dp.call_count), (int(cp == 8), int(dp == 8)))
                self.assertEqual(loader.consumer_rank, 3)
                with self.assertRaises(ValueError):
                    loader._state_for_key(None, is_reload=True)
                with patch.object(group, "world_size", 4), self.assertRaises(ValueError):
                    loader.load_model(cfg, None)

    def test_producer_identity(self):
        attrs = dict(tp_size=1, tp_rank=0, dp_size=8, dp_rank=0, pp_size=1, pp_rank=0,
                     is_draft=False, model_arch="GlmLoopForConditionalGeneration",
                     enable_expert_parallel=True, revision="keep", device_uuid="gpu")
        key = make_dataclass("Key", attrs.keys(), frozen=True)(**attrs)
        for rank in range(8):
            self.assertEqual(producer_key(replace(key, dp_rank=rank), rank),
                             replace(key, tp_rank=rank, tp_size=8, dp_size=1))
            cp_key = replace(key, dp_size=1)
            self.assertEqual(producer_key(cp_key, rank, pcp=True), replace(cp_key, tp_rank=rank, tp_size=8))
            with self.assertRaises(ValueError):
                producer_key(key, rank, pcp=True)
        for field, value in dict(dp_size=1, dp_rank=1, tp_size=8, tp_rank=1, pp_size=2,
                                 enable_expert_parallel=False, is_draft=True, model_arch="other").items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                producer_key(replace(key, **{field: value}), 0)

    def test_private_padding_and_block_table(self):
        bucket = object.__new__(LocalBucket)
        bucket.runner = SimpleNamespace(block=4, limit=4096, sparse_dp=True)
        bucket.width, bucket.capacity = 2, 16
        bucket.rows = torch.empty(2, 2048, dtype=torch.long)
        bucket.hidden = torch.empty(2, 1)
        bucket.position = torch.empty(2, dtype=torch.long)
        bucket.local_live = torch.empty(1, dtype=torch.int32)
        bucket.padding = torch.arange(16, 32)
        table = torch.tensor([[3, 1], [-1, -1]], dtype=torch.int32)
        with patch.object(bucket, "_step", return_value=None):
            bucket.forward(torch.ones(2, 1), torch.tensor([5, -1]), table, torch.tensor([5, -1]))
        self.assertEqual(bucket.local_live.item(), 1)
        self.assertEqual(bucket.write.tolist(), [5, 17])
        self.assertEqual(bucket.rows[0, :6].tolist(), [12, 13, 14, 15, 4, 5])
        self.assertTrue((bucket.rows[1] == 17).all())
        self.assertTrue((bucket.window[1] == 17).all())
        self.assertTrue((bucket.table[1] == 0).all())

    def test_sparse_position_beyond_dense_bank(self):
        bucket = object.__new__(LocalBucket)
        bucket.runner = SimpleNamespace(block=16, limit=4096, sparse_dp=True)
        bucket.width, bucket.capacity = 1, 4096
        bucket.rows = torch.empty(1, 2048, dtype=torch.long)
        bucket.hidden = torch.empty(1, 1)
        bucket.position = torch.empty(1, dtype=torch.long)
        bucket.local_live = torch.empty(1, dtype=torch.int32)
        bucket.padding = torch.arange(4096, 4104)
        table = torch.arange(256, dtype=torch.int32)[None]
        with patch.object(bucket, "_step", return_value=None):
            bucket.forward(torch.ones(1, 1), torch.tensor([2065]), table, torch.tensor([2065]))
        self.assertEqual(bucket.rows[0, -1].item(), 2047)
        self.assertEqual(bucket.window[0, -1].item(), 2065)
        self.assertEqual(bucket.write.item(), 2065)

    def test_mixed_cache_tail_and_idle_ranks(self):
        groups = [[129, 16, 17], [1, 2], [], [], [2065], [], [32], []]
        prefix, tail, decode = prompt_waves([[(n, 0) for n in group] for group in groups], 16)
        self.assertEqual(prefix[0], [(0, 0, 128, 0), (2, 145, 161, 0)])
        self.assertEqual(tail[0], [(1, 129, 145, 0)])
        self.assertEqual(decode[0], [(0, 128, 129, 0), (2, 161, 162, 0)])
        self.assertEqual(decode[4], [(0, 2064, 2065, 0)])
        for rank, lengths in enumerate(groups):
            indices = [i for wave in (prefix, tail, decode) for _, a, b, _ in wave[rank] for i in range(a, b)]
            self.assertEqual(sorted(indices), list(range(sum(lengths))))

    def test_absolute_tail_after_chunked_prefill(self):
        # The same final block must be routed identically if another
        # Decode takes one of the 512 available rows in the previous step.
        for total in (513, 514, 2049, 2065, 4101):
            boundary = (total - 1) // 16 * 16
            for start in (boundary, boundary - 1, boundary - 15):
                with self.subTest(total=total, start=start):
                    group = [(1, 3), (total - start, start % 16)]
                    groups = [[], [], group, [], [(15, 15)], [], [], []]
                    plan = list(prompt_batches(groups, 16))
                    segments = [(decode, a + start - 1, b + start - 1)
                                for decode, rows in plan for i, a, b, _ in rows[2] if i == 1]
                    self.assertEqual(segments[-1], (total - boundary == 1, boundary, total))
                    if start < boundary:
                        self.assertEqual(segments[0], (False, start, boundary))

    def test_mixed_offsets_cover_each_row_once(self):
        # Include a partially written final block and two idle ranks.
        for offset in range(16):
            groups = [[], [(2, offset), (17, 15)], [(1, 0)], [], [(513, 0)],
                      [(511, offset)], [(1, 15), (34, 7)], [(16, offset)]]
            plan = list(prompt_batches(groups, 16))
            for rank, group in enumerate(groups):
                start = 0
                for i, (n, first) in enumerate(group):
                    rows = [(decode, a, b) for decode, wave in plan
                            for owner, a, b, _ in wave[rank] if owner == i]
                    covered = [j for _, a, b in rows for j in range(a, b)]
                    self.assertEqual(covered, list(range(start, start + n)))
                    last = (first + n - 1) // 16
                    tail = [j for j in range(n) if (first + j) // 16 == last]
                    self.assertEqual(rows[-1], (len(tail) == 1, start + tail[0], start + n))
                    start += n

    def test_bounded_last_block_batches(self):
        groups = [[(16, 0)] * 16, [(1, 0)], [], [], [], [], [], [(3, 0)]]
        first, second, decode = list(prompt_batches(groups, 16))
        self.assertFalse(first[0] or second[0])
        self.assertTrue(decode[0])
        self.assertEqual(len(first[1][0]), 8)
        self.assertEqual(second[1][0][0], (8, 128, 144, 0))
        self.assertEqual(first[1][7], [(0, 0, 3, 0)])
        self.assertEqual(second[1][7], [])

    def test_resumed_cp_lane(self):
        groups = [[(511, 15)], [], [], [], [], [], [], []]
        prefix, tail, _ = prompt_waves(groups, 16)
        self.assertEqual(prefix[0], [(0, 0, 1, 15), (0, 1, 497, 0)])
        self.assertEqual(tail[0], [(0, 497, 511, 0)])
        plan = list(prompt_batches(groups, 16))
        self.assertEqual([wave[0] for _, wave in plan], [[prefix[0][0]], [prefix[0][1]], tail[0]])
        whole = PromptLayout([[(16, 0)]] + [[]] * 7, 0, "cpu")
        last = PromptLayout([[(1, 15)]] + [[]] * 7, 0, "cpu")
        torch.testing.assert_close(last.dest, whole.dest[-1:])

    def test_ragged_prompt_reduction(self):
        groups = [[], [9], [], [1, 2], [], [], [8, 2], []]
        segments = [[(n, 0) for n in group] for group in groups]
        plans = [PromptLayout(segments, rank, "cpu") for rank in range(8)]
        plan = plans[0]
        self.assertEqual(plan.width, 10)
        self.assertEqual(plan.stride, 6)
        self.assertEqual(len(plan.live), 22)
        self.assertEqual(len(plan.dest.unique()), 22)
        self.assertEqual(plan.dest[:9].tolist(), [0, 1, 6, 7, 12, 13, 18, 19, 24])
        self.assertEqual(plan.live[9:12].tolist(), [30, 31, 32])
        torch.testing.assert_close(torch.cat([p.owned for p in plans]), plan.dest)
        self.assertEqual(plans[4].owned.numel(), 0)

    def test_split_tile_keeps_causal_bank_shapes(self):
        # Match the final two-query SDPA tile of a full 512-row step. The
        # first call has no slot for row 511, so its future key must be masked.
        runner = object.__new__(native_dp.NativeDP)
        runner.graph_mla, runner.block = None, 16
        page = torch.zeros(512, 576)
        runner.kv_page = lambda slot: page
        runner.project = lambda x, pair: x
        layer = dict(knorm=torch.ones(512), qb=None, out=None)
        calls = []

        def attend(q, bank, pos, selected, window):
            calls.append((len(q), len(bank), len(window), pos.tolist()))
            if len(bank) > pos.max().item() + 1:
                torch.testing.assert_close(bank[-1], bank[-2])
                torch.testing.assert_close(window[-1], window[-2])
            return q.flatten(1)

        def run(start, end):
            pos = torch.arange(start, end)
            runner.parts = [(slice(0, len(pos)), torch.arange(end), 496 - 127)]
            runner.write = pos
            y = runner.attention(torch.zeros(len(pos), 64 * 256), torch.ones(len(pos), 576),
                                 (), pos, layer, 54, None)
            self.assertEqual(len(y), len(pos))
            return calls[-1]

        with patch.object(native_dp, "expand", lambda x, layer: x), \
             patch.object(native_dp, "rotary", lambda x: x), \
             patch.object(native_dp.ops, "attend", attend):
            self.assertEqual(run(496, 511), (2, 512, 129, [510, 510]))
            self.assertEqual(torch.count_nonzero(page[511]).item(), 0)
            self.assertEqual(run(511, 512), (2, 512, 129, [511, 511]))
            self.assertEqual(run(496, 512), (2, 512, 129, [510, 511]))

    def test_swa_after_selected_history(self):
        main = SimpleNamespace(data=torch.arange(4096).view(-1, 1).expand(-1, 576))
        tail = SimpleNamespace(data=main.data + 5000)
        ids = torch.arange(2048)[None].repeat(2, 1)
        last = torch.stack([torch.arange(128), torch.arange(3968, 4096)])
        out = dp_sparse.read(main, tail, ids, last, torch.tensor([1, 4095]))
        self.assertEqual(out[0, :4, 0].tolist(), [0, 1, 5000, 5001])
        self.assertEqual(out[1, 2047:2050, 0].tolist(), [2047, 8968, 8969])
        self.assertEqual(out[1, -1, 0].item(), 9095)
