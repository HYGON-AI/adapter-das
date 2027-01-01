# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Small local fixtures for the two-node safetensors preflight."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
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

    def scale_fixture(self):
        weight = self.p / "a.safetensors"
        shard(weight, {"layer.weight_scale_inv": self.w})
        mapping = {"layer.scale": weight.name, "bias": "b.safetensors"}
        index = {"weight_map": mapping, "metadata": {"total_size": 8, "format": "pt"}}
        (self.p / pd.INDEX).write_text(json.dumps(index))
        return index

    def test_scale_index_is_explicit_and_preserves_source(self):
        before = self.scale_fixture()
        with self.assertRaisesRegex(ValueError, "weight_map disagrees"):
            pd.signature(self.p, full=True)
        result = subprocess.run(
            [sys.executable, "-S", "-m", "tools.vllm_pd_checkpoint",
             "scale-index", str(self.p)], capture_output=True, text=True, check=True,
        )
        repaired = json.loads(result.stdout)
        self.assertEqual(json.loads((self.p / pd.INDEX).read_text()), before)
        self.assertEqual(repaired["metadata"], before["metadata"])
        self.assertEqual(repaired["weight_map"],
                         {"layer.weight_scale_inv": "a.safetensors", "bias": "b.safetensors"})
        (self.d / pd.INDEX).write_text(result.stdout)
        (self.d / "a.safetensors").write_bytes((self.p / "a.safetensors").read_bytes())
        self.assertEqual(pd.signature(self.d, full=True)["tensors"], 2)

    def test_scale_index_rejects_invalid_sources(self):
        for fault in ("owner", "collision", "missing", "other", "size", "duplicate"):
            with self.subTest(fault=fault):
                data = self.scale_fixture()
                mapping = data["weight_map"]
                if fault == "owner":
                    mapping["layer.scale"] = "b.safetensors"
                elif fault == "collision":
                    mapping["layer.weight_scale_inv"] = "a.safetensors"
                elif fault == "missing":
                    del mapping["bias"]
                elif fault == "other":
                    mapping["bad"] = mapping.pop("bias")
                elif fault == "size":
                    data["metadata"]["total_size"] = 123
                else:
                    shard(self.p / "b.safetensors", {"layer.weight_scale_inv": self.w})
                (self.p / pd.INDEX).write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    pd.scale_index(self.p)

    def test_scale_index_requires_a_stale_scale_alias(self):
        with self.assertRaisesRegex(ValueError, "no stale"):
            pd.scale_index(self.p)

    def test_header_index_repairs_only_derived_metadata(self):
        for location, size in ((False, True), (True, False), (True, True)):
            with self.subTest(location=location, size=size):
                source = self.p / pd.INDEX
                stale = dict(self.mapping)
                if location:
                    stale["bias"] = stale["w"]
                    stale["w"] = "b.safetensors"
                source.write_text(json.dumps({"weight_map": stale, "metadata": {
                    "total_size": 16 if size else 8, "format": "pt"}}))
                original = source.read_bytes()
                with self.assertRaises(ValueError):
                    pd.signature(self.p)
                result = subprocess.run(
                    [sys.executable, "-S", "-m", "tools.vllm_pd_checkpoint",
                     "header-index", str(self.p)], capture_output=True, text=True, check=True)
                self.assertEqual(source.read_bytes(), original)
                self.assertEqual(json.loads(result.stdout), {
                    "weight_map": self.mapping, "metadata": {"total_size": 8, "format": "pt"}})
                (self.d / pd.INDEX).write_text(result.stdout)
                self.assertEqual(pd.signature(self.d, full=True)["payload_bytes"], 8)

    def test_header_index_cannot_hide_missing_or_unlisted_tensors(self):
        for mapping in (self.mapping, {"w": "a.safetensors"},
                        {"w": "a.safetensors", "bias": "a.safetensors"},
                        {**self.mapping, "extra.scale": "a.safetensors"},
                        {"w": "a.safetensors", "wrong": "b.safetensors"},
                        {**self.mapping, "bias": "missing.safetensors"}):
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                (self.p / pd.INDEX).write_text(json.dumps({"weight_map": mapping}))
                pd.header_index(self.p)
        self.scale_fixture()
        with self.assertRaises(ValueError):
            pd.header_index(self.p)

    def test_header_index_requires_intact_payload_and_numeric_size(self):
        for size in (True, -1, "8"):
            (self.p / pd.INDEX).write_text(json.dumps({
                "weight_map": self.mapping, "metadata": {"total_size": size}}))
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "invalid index"):
                pd.header_index(self.p)
        (self.p / pd.INDEX).write_text(json.dumps({
            "weight_map": self.mapping, "metadata": {"total_size": 16}}))
        shard(self.p / "a.safetensors", {"w": self.w}, payload=b"abc")
        with self.assertRaisesRegex(ValueError, "payload size mismatch"):
            pd.header_index(self.p)

    def test_only_full_mode_detects_changed_payload(self):
        shard(self.d / "a.safetensors", {"w": self.w}, b"abce")
        with patch.object(pd.checkpoint_files, "fingerprint", side_effect=AssertionError):
            pd.compare(pd.signature(self.p), pd.signature(self.d))
        with self.assertRaisesRegex(ValueError, "weights_sha256"):
            pd.compare(pd.signature(self.p, full=True), pd.signature(self.d, full=True))
        with self.assertRaisesRegex(ValueError, "mode"):
            pd.compare(pd.signature(self.p), pd.signature(self.p, full=True))

    def test_parallel_hashes_match_serial_with_two_distinct_passes(self):
        serial = pd.signature(self.p, full=True)
        files = pd.checkpoint_files
        digest = files._digest
        # Synchronize only the two shards, so a serial implementation cannot
        # silently accept --workers while leaving the first shard blocked.
        barrier = threading.Barrier(2, timeout=10)
        calls = []

        def recorded(path):
            if path.suffix == ".safetensors":
                calls.append(path.name)
                barrier.wait()
            return digest(path)

        with patch.object(files, "_digest", recorded):
            self.assertEqual(serial, pd.signature(self.d, full=True, workers=2))
        self.assertCountEqual(calls[:2], self.mapping.values())
        self.assertCountEqual(calls[2:], self.mapping.values())

    def test_parallel_confirmation_rejects_changed_bytes_even_with_same_stamp(self):
        files = pd.checkpoint_files
        digest = files._digest
        seen = set()

        def changed(path):
            if path.name == "b.safetensors":
                if path in seen:
                    return "0" * 64
                seen.add(path)
            return digest(path)

        with patch.object(files, "_digest", changed), self.assertRaisesRegex(ValueError, "bytes changed"):
            pd.signature(self.p, full=True, workers=2)
        for workers in (True, 0, -1, 1.25):
            with self.subTest(workers=workers), self.assertRaisesRegex(ValueError, "workers"):
                pd.signature(self.p, full=True, workers=workers)
        with self.assertRaisesRegex(ValueError, "requires --full"):
            pd.signature(self.p, workers=2)

    def test_assets_cannot_change_between_parsing_and_both_hash_passes(self):
        files = pd.checkpoint_files
        fingerprint = files.fingerprint
        for name, before, after in (
            ("config.json", b'{"hidden_size":2}', b'{"hidden_size":4}'),
            ("chat_template.jinja", b"prompt A", b"prompt B"),
        ):
            path = self.p / name

            def changed(root, *, workers):
                path.write_bytes(after)
                return fingerprint(root, workers=workers)

            for workers in (1, 2):
                with self.subTest(name=name, workers=workers):
                    path.write_bytes(before)
                    with patch.object(files, "_identity", return_value="cached"), \
                            patch.object(files, "fingerprint", changed), \
                            self.assertRaisesRegex(ValueError, f"asset bytes changed.*{name}"):
                        pd.signature(self.p, full=True, workers=workers)

    def test_parallel_read_failure_aborts_either_pass(self):
        files = pd.checkpoint_files
        digest = files._digest
        for fail_on in (1, 2):
            reads = 0

            def faulty(path):
                nonlocal reads
                if path.name == "b.safetensors":
                    reads += 1
                    if reads == fail_on:
                        raise OSError("shard read failed")
                return digest(path)

            with self.subTest(fail_on=fail_on), patch.object(files, "_digest", faulty), \
                    self.assertRaisesRegex(OSError, "shard read failed"):
                pd.signature(self.p, full=True, workers=2)

    def test_full_scan_rejects_transient_inventory_loss(self):
        files = pd.checkpoint_files
        report = files.fingerprint(self.p, workers=2)
        del report["b.safetensors"]
        with patch.object(files, "fingerprint", return_value=report), \
                self.assertRaisesRegex(ValueError, "inventory changed"):
            pd.signature(self.p, full=True, workers=2)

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
        for i, root in enumerate((self.p, self.d)):
            reports[i].write_bytes(subprocess.check_output([*cmd, "scan", root, "--full", "--workers", str(i + 1)]))
        self.assertIn(b"Full shard hashes", subprocess.check_output([*cmd, "compare", *reports]))
        reports[0].write_bytes(subprocess.check_output([*cmd, "scan", self.p]))
        (self.d / "tokenizer_config.json").write_text('{"chat_template":"changed"}')
        reports[1].write_bytes(subprocess.check_output([*cmd, "scan", self.d]))
        bad = subprocess.run([*cmd, "compare", *reports], capture_output=True)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn(b"assets_sha256", bad.stderr)
