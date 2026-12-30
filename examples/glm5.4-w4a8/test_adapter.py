# SPDX-License-Identifier: Apache-2.0
"""Run in the matching HCU image. Uses CPU only, no checkpoint writes."""
import json
import os
import re
import unittest
from unittest.mock import patch
from pathlib import Path
import torch

from hcu_adapter.features.glm54.engine import token_pages
from hcu_adapter.features.glm54.preload import bind_weights, checkpoint_id, layer_view, publish_layer
from hcu_adapter.features.glm54 import model
from hcu_adapter.features.glm54.model import attention, check_config, rotary, index_features


class TestAdapter(unittest.TestCase):
    def test_static_expert_routes(self):
        from check_static_layer import local_routes

        for slots in (32, 33):
            order = list(range(256)) if slots == 32 else [
                e for rank in range(8)
                for e in [*range(rank * 32, rank * 32 + 32), (rank * 32 + 32) % 256]
            ]
            row, ids, weights, counts = local_routes([order] * 75, "cpu")
            self.assertEqual(row, order[:slots])
            self.assertEqual(ids.shape, (slots, 8))
            self.assertEqual(ids[:, 0].tolist(), list(range(slots)))
            self.assertEqual(torch.bincount(ids.flatten()).tolist(), counts)
            self.assertEqual(weights.sum(1).tolist(), [1] * slots)
        with self.assertRaisesRegex(ValueError, "static layout"):
            local_routes(None, "cpu")

    def test_default_registration(self):
        from hcu_adapter.features.glm54 import register
        with patch.dict(os.environ, {}, clear=True), patch("hcu_adapter.features.glm54.plugin.register") as activate:
            register()
            activate.assert_called_once_with()
            self.assertNotIn("GLM54_PCP", os.environ)

    def test_preload_worker_uses_packaged_map(self):
        import runpy
        from hcu_adapter.features.glm54 import preload
        from hcu_vllm_das.parallel.glm54_placement import digest

        with (patch.dict(os.environ, {}, clear=True), patch.object(preload, "_use_08", False),
              patch("vllm.plugins.load_general_plugins")):
            preload.static_layout.cache_clear()
            self.addCleanup(preload.static_layout.cache_clear)
            runpy.run_path(str(Path(__file__).with_name("preload_cli.py")), run_name="__mp_main__")
            data = Path(preload.__file__).with_name("pcp_c4_08.json")
            self.assertEqual(digest(preload.static_layout()), json.loads(data.read_text())["map_hash"])

    def test_ipc_guard_before_checkpoint_access(self):
        from types import SimpleNamespace as NS
        from hcu_adapter.features.glm54 import engine, preload
        from hcu_vllm_das.parallel import glm54_decode

        cfg = NS(
            speculative_config=None,
            model_config=NS(model=os.environ["MODEL"], max_model_len=2048,
                            dtype=torch.bfloat16, enforce_eager=True),
            parallel_config=NS(tensor_parallel_size=8, prefill_context_parallel_size=1, enable_expert_parallel=True,
                               data_parallel_size=1, pipeline_parallel_size=1, enable_eplb=False),
            scheduler_config=NS(max_num_seqs=8),
            cache_config=NS(block_size=16, enable_prefix_caching=False, cache_dtype="auto"),
        )
        group = NS(device_group=None)
        with (patch.object(model.dist, "get_rank", return_value=0),
              patch.object(model.dist, "get_world_size", return_value=8),
              patch.object(engine, "get_tp_group", return_value=group),
              patch.object(engine, "get_ep_group", return_value=group),
              patch.object(engine, "Attention", side_effect=lambda *a, **kw: torch.nn.Identity()),
              patch.object(glm54_decode, "library_path"), patch.object(preload, "use_default_08"),
              patch.object(model, "checkpoint_id", side_effect=AssertionError("disk access")) as disk):
            for fmt, fp8 in (("ipc_cache", False), ("ipc_cache", True), ("auto", True), ("auto", False)):
                cfg.load_config = NS(load_format=fmt)
                cfg.additional_config = {"glm54_decode": {"profile": "fp8_flashmla"}} if fp8 else {}
                with self.subTest(fmt=fmt, fp8=fp8), patch.dict(os.environ, {}, clear=True):
                    net = engine.GlmLoopForConditionalGeneration(vllm_config=cfg)
                    disk.reset_mock()
                    if fmt == "ipc_cache" or fp8:
                        for value in (None, "0"):
                            if value:
                                os.environ["GLM54_IPC_ONLY"] = value
                            with self.assertRaisesRegex(RuntimeError, "Checkpoint reload disabled"):
                                net.load_weights(())
                        disk.assert_not_called()
                    else:
                        # A normal preload must still reach the checkpoint reader.
                        with self.assertRaisesRegex(AssertionError, "disk access"):
                            net.load_weights(())
                        disk.assert_called_once()

    def test_native_ipc_never_reads_checkpoint(self):
        from types import SimpleNamespace as NS
        from hcu_adapter.features.glm54 import engine, preload, runtime

        group = NS(device_group=None)
        for cp, dp in ((8, 1), (1, 8)):
            cfg = NS(
                parallel_config=NS(prefill_context_parallel_size=cp, data_parallel_size=dp,
                                   tensor_parallel_size=1, pipeline_parallel_size=1, enable_eplb=False,
                                   decode_context_parallel_size=1, enable_expert_parallel=True),
                load_config=NS(load_format="glm54_ipc"), additional_config={}, speculative_config=None,
                model_config=NS(model=os.environ["MODEL"], max_model_len=4096),
                scheduler_config=NS(max_num_seqs=16), cache_config=NS(block_size=16))
            with (self.subTest(cp=cp, dp=dp), patch.dict(os.environ, {}, clear=True),
                  patch.object(model.dist, "get_rank", return_value=0),
                  patch.object(model.dist, "get_world_size", return_value=8),
                  patch.object(engine, "get_tp_group", return_value=group),
                  patch.object(engine, "get_ep_group", return_value=group),
                  patch("vllm.distributed.parallel_state.get_pcp_group", return_value=group),
                  patch("vllm.distributed.parallel_state.get_dp_group", return_value=group),
                  patch("hcu_adapter.features.glm54.pcp.check"),
                  patch("hcu_adapter.features.glm54.native_dp.check", return_value=(1, 2, 4, 8, 12, 16)),
                  patch("hcu_vllm_das.parallel.glm54_c4.library") as c4,
                  patch.object(runtime, "decode_library") as decode,
                  patch.object(runtime, "graph_libraries"), patch.object(preload, "use_default_08") as layout,
                  patch.object(engine, "Attention", side_effect=lambda *a, **kw: torch.nn.Identity()),
                  patch.object(model, "checkpoint_id", side_effect=AssertionError("disk access")) as disk):
                net = engine.GlmLoopForConditionalGeneration(vllm_config=cfg)
                self.assertEqual((net.pcp, net.native_dp), (cp == 8, dp == 8))
                self.assertEqual((c4.called, decode.called), (cp == 8, dp == 8))
                layout.assert_called_once_with()
                with self.assertRaisesRegex(RuntimeError, "Checkpoint reload disabled"):
                    net.load_weights(())
                disk.assert_not_called()

                cfg.load_config.load_format = "glm54_direct"
                direct = engine.GlmLoopForConditionalGeneration(vllm_config=cfg)
                self.assertEqual((direct.pcp, direct.native_dp), (cp == 8, dp == 8))
                with self.assertRaisesRegex(AssertionError, "disk access"):
                    direct.load_weights(())
                disk.assert_called_once_with(direct.text.path, 0)

    def test_ifb_weight_source(self):
        from types import SimpleNamespace as NS
        from hcu_adapter.features.glm54 import engine, ifb, preload

        cfg = NS(parallel_config=NS(prefill_context_parallel_size=1, data_parallel_size=8,
                                   tensor_parallel_size=1, pipeline_parallel_size=1, enable_eplb=False,
                                   decode_context_parallel_size=1, enable_expert_parallel=True),
                 load_config=NS(load_format="glm54_ifb"), cache_config=NS(cache_dtype="auto"),
                 model_config=NS(model=os.environ["MODEL"], dtype=torch.bfloat16))
        group = NS(device_group=None)
        with (patch.dict(os.environ, {}, clear=True),
              patch.object(model.dist, "get_rank", return_value=5),
              patch.object(model.dist, "get_world_size", return_value=8),
              patch("vllm.distributed.get_dp_group", return_value=group),
              patch.object(engine, "get_ep_group", return_value=group),
              patch.object(preload, "use_default_08"),
              patch.object(ifb, "make_slots", return_value=torch.nn.ModuleList()),
              patch.object(ifb, "IFBStack", return_value=torch.nn.Identity()),
              patch.object(model, "checkpoint_id", side_effect=AssertionError("disk access")) as disk):
            ipc = engine.GlmLoopForConditionalGeneration(vllm_config=cfg)
            with self.assertRaisesRegex(RuntimeError, "Checkpoint reload disabled"):
                ipc.load_weights(())
            disk.assert_not_called()
            cfg.load_config.load_format = "glm54_ifb_direct"
            direct = engine.GlmLoopForConditionalGeneration(vllm_config=cfg)
            self.assertTrue(direct.ifb)
            with self.assertRaisesRegex(AssertionError, "disk access"):
                direct.load_weights(())
            disk.assert_called_once_with(direct.text.path, 5)

    def test_native_ipc_sockets(self):
        import socket
        import tempfile
        from types import SimpleNamespace
        from vllm.model_executor.model_loader.weight_cache import protocol
        from vllm.model_executor.model_loader.weight_cache.ipc_loader import IpcModelLoader
        from hcu_adapter.features.glm54.runtime import ipc_config, ipc_directory

        # Keep the real per-user cache untouched, even with a live preload.
        with tempfile.TemporaryDirectory() as root, patch.object(tempfile, "tempdir", root):
            for override in ("", str(Path(root) / "private")):
                with self.subTest(directory=override), patch.dict(os.environ, {"GLM54_IPC_DIR": override}):
                    producer = ipc_directory(producer=True)
                    directory = protocol.get_socket_dir(producer)
                    protocol.ensure_private_socket_dir(directory, strict_perms=producer is None)
                    loader = IpcModelLoader(SimpleNamespace(model_loader_extra_config=ipc_config()))
                    self.assertFalse(loader.fallback)
                    self.assertEqual(loader.mode, "zero_copy")
                    self.assertEqual(loader.socket_dir, override or None)
                    for rank in range(8):
                        uid = f"test-device-{rank}"
                        path = protocol.get_socket_path(uid, producer)
                        target = protocol.get_socket_path(uid, loader.socket_dir)
                        self.assertEqual(path, target)
                        with socket.socket(socket.AF_UNIX) as server, socket.socket(socket.AF_UNIX) as client:
                            server.bind(path)
                            os.chmod(path, 0o600)
                            server.listen(1)
                            protocol.verify_socket_owner(target)
                            client.settimeout(2)
                            client.connect(target)
                            with server.accept()[0] as conn:
                                conn.sendall(bytes([rank]))
                                self.assertEqual(client.recv(1), bytes([rank]))

    def test_ipc_views(self):
        root = Path(os.environ["MODEL"])
        producer = torch.nn.Module()
        consumer = torch.nn.Module()
        consumer.path, consumer.rank, consumer.layers = root, 2, []
        consumer.indexers = ["full", "shared", "shared", "full"]
        for i, kind in enumerate(consumer.indexers):
            original = layer_view(i, kind == "full", lambda *_: torch.randn(2))
            self.assertEqual(publish_layer(producer, i, original), original)
        for key in ("gate_w0", "gate_w1", "gate_b0", "gate_b1"):
            producer.register_buffer(key, torch.randn(2))
        producer.register_buffer("cache_" + checkpoint_id(root, 3), torch.tensor(3))
        for name, value in producer.named_buffers():
            consumer.register_buffer(name, value)
        with self.assertRaises(RuntimeError):
            bind_weights(consumer)
        consumer.rank = 3
        bind_weights(consumer)
        self.assertIs(consumer.layers[3]["packed"][1], producer.layer3_packed1)
        self.assertIs(consumer.layers[3]["index"]["wk"][0], producer.layer3_wk0)
        self.assertNotIn("index", consumer.layers[1])
        self.assertIs(consumer.gates[1][0], producer.gate_w1)

    def test_shared_indices_survive_mlp(self):
        # Run all 106 control-flow steps, replacing the heavy arithmetic.
        from types import SimpleNamespace
        kinds = json.loads((Path(os.environ["MODEL"]) / "config.json").read_text())["text_config"]["indexer_types"]
        layers = []
        for i, kind in enumerate(kinds):
            layer = dict(pre=None, post=None, qnorm=None, knorm=None, qa=2048, qb=2048,
                         ka=576, kb=3584, out=6144, gate=1, up=1, down=6144)
            if kind == "full":
                layer["index"] = i
            layers.append(layer)
        net = SimpleNamespace(inv=torch.ones(32), tp=None, ep=None, norm=None, rank=0,
                              gates=[(torch.zeros(1, 6144), None)] * 2, layers=layers)
        seen = []
        def record(q, banks, positions, selected):
            seen.append(selected.item())
            return torch.zeros(1, 2048)
        def choose(a, q, cs, pos, layer, index_cache, slot):
            self.assertFalse(54 <= slot < 82)
            return torch.tensor([layer])
        with patch.object(model, "select_history", choose), patch.object(model, "attention", record), \
             patch.object(model, "w8", lambda x, n: torch.zeros(1, n)), \
             patch.object(model, "routed", lambda *args: 0), patch.object(model.dist, "all_reduce"):
            model.LoopText.forward(net, torch.zeros(1, 6144), torch.tensor([2050]),
                                   lambda slot, bank: [bank], object())
        expected = [max(j for j in range(i+1) if kinds[j] == "full") for i in range(78)]
        self.assertEqual(seen, expected[:54] + expected[26:])

    def test_index_gather_is_scoped_to_one_suffix_slot(self):
        from types import SimpleNamespace
        cfg = json.loads((Path(os.environ["MODEL"]) / "config.json").read_text())
        kinds = cfg["text_config"]["indexer_types"]
        layers = [dict(pre=None, post=None, qkv=None, qnorm=None) for _ in kinds]
        for i, kind in enumerate(kinds):
            if kind == "full":
                layers[i]["index"] = i
        net = SimpleNamespace(inv=torch.ones(32), norm=None,
                              gates=[(torch.zeros(1, 6144), None)] * 2)
        expected = [i if i < 54 else i+28 for i,k in enumerate(kinds) if k == "full"]
        staged_slots, seen = [], []

        def stage(a, q, kv, cs, pos, layer, slot):
            staged_slots.append(slot)
            return layer["index"], slot

        def attend(q, kv, cs, pos, layer, slot, selected, *, staged=None):
            self.assertEqual(staged, slot if slot in expected else None)
            seen.append(selected)
            return 0

        phase = SimpleNamespace(layers=layers, suffix=object(), index_dst=object(),
                                project=lambda *_: torch.zeros(1, 2624),
                                stage_indexed=stage, attention=attend, mlp=lambda *_: 0)
        model.LoopText.forward(net, torch.zeros(1,6144), torch.tensor([131072]),
                               None, object(), phase=phase)
        self.assertEqual(staged_slots, expected)
        prior = [max(j for j in range(i+1) if kinds[j]=="full") for i in range(78)]
        self.assertEqual(seen, prior[:54] + prior[26:])

    def test_page_layout(self):
        raw = torch.zeros(4, 16, 8, 512, dtype=torch.bfloat16)
        pages = token_pages(raw.transpose(1, 2), 16)
        ids = torch.tensor([47, 48, 3])
        vals = torch.arange(3*8*2*256).view(3, 8, 2, 256).bfloat16()
        pages.index_copy_(0, ids, vals)
        for j, idx in enumerate(ids.tolist()):
            self.assertTrue(torch.equal(raw[idx//16, idx%16], vals[j].flatten(1)))
        with self.assertRaises(ValueError):
            token_pages(raw, 16)

    def test_bank_attention(self):
        torch.manual_seed(5)
        q = torch.randn(3, 8, 256)
        positions = torch.tensor([127, 128, 129])
        bank = torch.randn(130, 2, 8, 256)
        extra = torch.randn_like(bank)
        for parts in [[bank], [bank, extra]]:
            result = attention(q, parts, positions)
            for j, i in enumerate(positions.tolist()):
                ref = [bank[:i+1]]
                if len(parts) == 2:
                    ref.append(extra[i-127:i+1])
                k, v = torch.cat(ref).unbind(1)
                out = torch.nn.functional.scaled_dot_product_attention(
                    q[j].unsqueeze(1), k.transpose(0,1), v.transpose(0,1))
                torch.testing.assert_close(result[j], out.flatten(), atol=1e-6, rtol=1e-4)

    def test_interleaved_rope(self):
        x = torch.randn(9, 8, 64)
        theta = torch.rand(9, 1, 32)
        ref = torch.view_as_complex(x.view(9, 8, 32, 2)) * torch.polar(torch.ones_like(theta), theta)
        torch.testing.assert_close(rotary(x, theta.cos(), theta.sin()), torch.view_as_real(ref).flatten(-2))

    def test_index_transform(self):
        mat = torch.ones(1, 1)
        for _ in range(7):
            mat = torch.kron(mat, torch.tensor([[1., 1.], [1., -1.]]))
        theta = torch.randn(3, 1, 32)
        x = torch.randn(3, 32, 128)
        rotated = rotary(x[..., :64], theta.cos(), theta.sin())
        src = torch.cat((rotated[..., ::2], rotated[..., 1::2], x[..., 64:]), -1)
        torch.testing.assert_close(index_features(x, (theta.cos(), theta.sin())),
                                   src @ mat / 128**.5, atol=2e-6, rtol=2e-5)

    def test_sparse_second_bank_is_independent(self):
        q = torch.zeros(1, 8, 256)
        src = torch.zeros(2049, 2, 8, 256)
        src[-1, 1] = 90
        current = torch.zeros_like(src)
        current[-1, 1] = 1
        current[-129, 1] = 99
        pos = torch.tensor([2048])
        # Exclude token 2048 from cycle 0, but still read it from cycle 1.
        out = attention(q, [src, current], pos, torch.arange(2048)[None])
        torch.testing.assert_close(out, torch.full_like(out, 1 / (2048+128)))
        with self.assertRaises(ValueError):
            attention(q, [src, current], pos)

    def test_checkpoint(self):
        root = Path(os.environ["MODEL"])
        conf = json.loads((root/"config.json").read_text())
        check_config(conf)
        conf["text_config"]["loop_cycles"] = 1
        with self.assertRaises(ValueError):
            check_config(conf)
        weights = json.loads((root/"model.safetensors.index.json").read_text())["weight_map"]
        self.assertEqual(len(set(weights.values())), 282)
        e = re.compile(r"model.language_model.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.(weight_packed|weight_scale|weight_shape)")
        counts = [0]*8
        for key in weights:
            m = e.fullmatch(key)
            if m and 3 <= int(m[1]) < 78:
                counts[int(m[2])//32] += 1
        self.assertEqual(counts, [75*32*3*3]*8)


    def test_static_placement_resolution(self):
        from hcu_adapter.features.glm54.preload import static_layout
        from hcu_vllm_das.parallel.glm54_placement import digest

        packaged = Path(__file__).parents[2] / "hcu_adapter/features/glm54/pcp_c4_08.json"
        expected = json.loads(packaged.read_text())["map_hash"]
        try:
            with patch.dict(os.environ, {"GLM54_C4": "1"}, clear=True):
                static_layout.cache_clear()
                self.assertEqual(digest(static_layout()), expected)
            with patch.dict(os.environ, {}, clear=True):
                static_layout.cache_clear()
                self.assertIsNone(static_layout())
            with patch.dict(os.environ, {"GLM54_C4": "1", "GLM54_STATIC_MAP": "/no/such/map"}, clear=True):
                static_layout.cache_clear()
                with self.assertRaises(FileNotFoundError):
                    static_layout()
        finally:
            static_layout.cache_clear()


    def test_decode_profile_admission(self):
        from types import SimpleNamespace
        from hcu_adapter.features.glm54.engine import decode_profile

        def config(settings, speculative=None, cp=1):
            pc = SimpleNamespace(prefill_context_parallel_size=cp)
            return SimpleNamespace(additional_config=settings, speculative_config=speculative, parallel_config=pc)

        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(decode_profile(config({})))
            self.assertTrue(decode_profile(config({"glm54_decode": {"profile": "fp8_flashmla"}})))
            with self.assertRaises(ValueError):
                decode_profile(config({"glm54_decode": {"profile": "fp8_flashmla"}}, object()))
            with self.assertRaises(ValueError):
                decode_profile(config({"glm54_decode": {"profile": "unknown"}}))
        with patch.dict(os.environ, {"GLM54_DECODE_FAST": "0"}, clear=True):
            with self.assertRaises(ValueError):
                decode_profile(config({"glm54_decode": {"profile": "fp8_flashmla"}}))
        with self.assertRaises(ValueError):
            decode_profile(config({"glm54_decode": {"profile": "fp8_flashmla"}}, cp=8))
        for scale in ("0.5", "invalid"):
            with self.subTest(scale=scale), patch.dict(os.environ, {"GLM54_MLA_KV_SCALE": scale}, clear=True):
                with self.assertRaisesRegex(ValueError, "GLM54_MLA_KV_SCALE=1"):
                    decode_profile(config({"glm54_decode": {"profile": "fp8_flashmla"}}))
        with patch.dict(os.environ, {"GLM54_MLA_KV_SCALE": "1.0"}, clear=True):
            self.assertTrue(decode_profile(config({"glm54_decode": {"profile": "fp8_flashmla"}})))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
