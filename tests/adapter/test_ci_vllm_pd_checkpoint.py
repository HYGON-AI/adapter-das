# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Small local fixtures for the two-node safetensors preflight."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import vllm_pd_checkpoint as pd


def shard(path, header, payload=b"abcd"):
    data = json.dumps(header).encode()
    path.write_bytes(len(data).to_bytes(8, "little") + data + payload)


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p, self.d = Path(tmp.name) / "source", Path(tmp.name) / "replica"
        self.mapping = {"w": "a.safetensors", "bias": "b.safetensors"}
        self.w = {"dtype": "BF16", "shape": [1, 2], "data_offsets": [0, 4]}
        for root in (self.p, self.d):
            root.mkdir()
            (root / "config.json").write_text('{"hidden_size":2,"model_type":"qwen"}')
            (root / "tokenizer.json").write_text('{"vocab":{"a":0,"b":1}}')
            (root / pd.INDEX).write_text(json.dumps(
                {"weight_map": self.mapping, "metadata": {"total_size": 8}}))
            shard(root / "a.safetensors", {"w": self.w})
            shard(root / "b.safetensors", {
                "bias": {"dtype": "F32", "shape": [], "data_offsets": [0, 4]}})

    def test_path_free_canonical_json(self):
        (self.d / "config.json").write_text('{"model_type":"qwen", "hidden_size":2}')
        (self.d / "tokenizer.json").write_text('{"vocab":{"b":1,"a":0}}')
        (self.d / pd.INDEX).write_text(json.dumps(
            {"metadata": {"total_size": 8}, "weight_map": dict(reversed(self.mapping.items()))}))
        for full in (False, True):
            sig = pd.signature(self.p, full=full)
            pd.compare(sig, pd.signature(self.d, full=full))
            self.assertNotIn("source", json.dumps(sig))
            self.assertEqual((sig["shards"], sig["tensors"], sig["payload_bytes"]), (2, 2, 8))

    def test_only_full_mode_detects_changed_payload(self):
        shard(self.d / "a.safetensors", {"w": self.w}, b"abce")
        with patch.object(pd.checkpoint_files, "fingerprint", side_effect=AssertionError):
            pd.compare(pd.signature(self.p), pd.signature(self.d))
        with self.assertRaisesRegex(ValueError, "weights_sha256"):
            pd.compare(pd.signature(self.p, full=True), pd.signature(self.d, full=True))
        with self.assertRaisesRegex(ValueError, "mode"):
            pd.compare(pd.signature(self.p), pd.signature(self.p, full=True))

    def test_header_order_and_same_byte_count_mutations(self):
        target = self.d / "a.safetensors"
        shard(target, {"w": dict(reversed(self.w.items()))})
        pd.compare(pd.signature(self.p), pd.signature(self.d))
        for change in (dict(shape=[2, 1]), dict(dtype="F16")):
            shard(target, {"w": dict(self.w, **change)})
            with self.assertRaisesRegex(ValueError, "headers_sha256"):
                pd.compare(pd.signature(self.p), pd.signature(self.d))

    def test_assets_required_and_compared(self):
        for name in ("config.json", "tokenizer.json"):
            path = self.d / name
            original = path.read_bytes()
            path.write_text('{"changed": true}')
            with self.assertRaisesRegex(ValueError, "assets_sha256"):
                pd.compare(pd.signature(self.p), pd.signature(self.d))
            path.unlink()
            with self.assertRaises(ValueError):
                pd.signature(self.d)
            path.write_bytes(original)

    def test_index_must_match_every_tensor_and_shard(self):
        path = self.d / pd.INDEX
        for mapping in ({"w": "b.safetensors", "bias": "a.safetensors"},
                        {"w": "a.safetensors"}, dict(self.mapping, extra="a.safetensors"),
                        dict(self.mapping, w="../a.safetensors"), dict(self.mapping, w="missing.safetensors")):
            path.write_text(json.dumps({"weight_map": mapping}))
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                pd.signature(self.d)
        path.write_text(json.dumps({"weight_map": self.mapping, "metadata": {"total_size": 1}}))
        with self.assertRaisesRegex(ValueError, "total_size"):
            pd.signature(self.d)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "sharded"):
            pd.signature(self.d)
        (self.d / "b.safetensors").unlink()
        self.assertEqual(pd.signature(self.d)["tensors"], 1)

    def test_invalid_tensor_and_truncated_shard(self):
        path = self.d / "a.safetensors"
        for change in (dict(shape=[-1]), dict(shape=[True, 2]), dict(dtype="unknown"),
                       dict(shape=[3]), dict(data_offsets=[1, 5]), dict(data_offsets=[0, 3])):
            shard(path, {"w": dict(self.w, **change)})
            with self.subTest(change=change), self.assertRaises(ValueError):
                pd.signature(self.d)
        for raw in (b"short", b"\xff" * 8, (12).to_bytes(8, "little") + b"{}"):
            path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "header length"):
                pd.signature(self.d)
        for data in (b"abc", b"abcde"):
            shard(path, {"w": self.w}, data)
            with self.assertRaisesRegex(ValueError, "payload size"):
                pd.signature(self.d)

    def test_duplicate_tensors_and_overlap(self):
        shard(self.d / "b.safetensors", {"w": self.w})
        with self.assertRaisesRegex(ValueError, "duplicate tensor"):
            pd.signature(self.d)
        shard(self.d / "b.safetensors", {"one": self.w, "two": self.w})
        with self.assertRaisesRegex(ValueError, "overlap"):
            pd.signature(self.d)
        (self.d / pd.INDEX).write_text(
            '{"weight_map": {"w": "a.safetensors", "w": "b.safetensors"}}')
        with self.assertRaisesRegex(ValueError, "duplicate JSON"):
            pd.signature(self.d)

    def test_identical_empty_or_incomplete_reports_never_pass(self):
        for bad in ({}, {"mode": "headers"}, dict(pd.signature(self.p), mode="full")):
            with self.assertRaises(ValueError):
                pd.compare(bad, bad)

    def test_cli_reports_scope_and_rejects_mismatch(self):
        cmd = [sys.executable, "-B", "-m", "tools.vllm_pd_checkpoint"]
        reports = []
        for root in (self.p, self.d):
            report = root.with_suffix(".json")
            report.write_bytes(subprocess.check_output([*cmd, "scan", root]))
            reports.append(report)
        output = subprocess.check_output([*cmd, "compare", *reports])
        self.assertIn(b"Weight contents were not checked", output)
        (self.d / "tokenizer_config.json").write_text('{"chat_template":"changed"}')
        reports[1].write_bytes(subprocess.check_output([*cmd, "scan", self.d]))
        bad = subprocess.run([*cmd, "compare", *reports], capture_output=True)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn(b"assets_sha256", bad.stderr)
