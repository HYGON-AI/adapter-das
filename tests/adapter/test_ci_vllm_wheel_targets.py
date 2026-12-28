# SPDX-License-Identifier: Apache-2.0
"""Native and compressed DTK device-code checks, without importing torch."""

import json
import struct
import unittest
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from tools.vllm_wheel_targets import MAGIC, inspect_section, inspect_wheel


def image(arch="gfx936"):
    name = f"hipv4-amdgcn-amd-amdhsa--{arch}".encode()
    header = MAGIC + struct.pack("<QQQQ", 1, len(MAGIC) + 32 + len(name), 64, len(name))
    return header + name + b"\x7fELF" + bytes(60)


def compressed(raw):
    data = zlib.compress(raw)
    return struct.pack("<4sHHQQQ", b"CCOB", 3, 0, 32 + len(data), len(raw), 0) + data


def library(data):
    header = bytearray(64)
    header[:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<Q", header, 40, 64)
    struct.pack_into("<HHH", header, 58, 64, 3, 1)
    names = b"\0.hip_fatbin\0on_gfx950\0"
    table = bytearray(192)
    struct.pack_into("<QQ", table, 64 + 24, 256, len(names))
    struct.pack_into("<I", table, 128, 1)
    struct.pack_into("<QQ", table, 128 + 24, 256 + len(names), len(data))
    return header + table + names + data


class WheelTargetsTests(unittest.TestCase):
    def test_development_images_use_separate_framework_versions(self):
        root = Path(__file__).resolve().parents[2]
        card = json.loads((root / "ci/line_card.json").read_text())
        if card["kind"] != "development":
            self.assertEqual(card["kind"], "release")
            return
        target = card["targets"]["vllm"]
        self.assertEqual(target["upstream_ref"], "v" + target["version"])
        self.assertRegex(target["upstream_sha"], r"^[a-f0-9]{40}$")
        workflow = (root / ".github/workflows/nightly-image.yml").read_text()
        docker = (root / "docker/Dockerfile.vllm").read_text()
        for image in ("sglang", "vllm"):
            self.assertIn(f'"image": "{image}"', workflow)
        for source in (workflow, docker):
            self.assertIn('["targets"]["vllm"]["version"]', source)
        self.assertIn("ci/line_version", workflow)
        self.assertNotIn("ci/line_version", docker)
        for package in ("vllm", "hcu_vllm_das_plugin"):
            self.assertIn(f"{package}==$(cat /tmp/vllm-version)", docker)

    def test_all_bundles_must_cover_target(self):
        for wrap in (bytes, compressed):
            with self.subTest(format=wrap):
                first = wrap(image()) + bytes(7)
                self.assertEqual(inspect_section(first + wrap(image()), {"gfx936"}),
                                 {"targets": ["gfx936"], "bundles": 2})
                with self.assertRaisesRegex(ValueError, "bundle 1 missing"):
                    inspect_section(first + wrap(image("gfx938")), {"gfx936"})

    def test_reject_corruption(self):
        for bad in (b"", b"not a bundle", image()[:-1], compressed(image())[:-1],
                    image() + b"truncated", image().replace(b"\x7fELF", b"FAKE")):
            with self.assertRaises(ValueError):
                inspect_section(bad, {"gfx936"})

    def test_stable_modules_and_host_symbol(self):
        with TemporaryDirectory() as tmp:
            wheel = Path(tmp) / "vllm-0.36.0-cp312-cp312-linux_x86_64.whl"
            with ZipFile(wheel, "w") as z:
                z.writestr("vllm/_C_stable_libtorch.abi3.so", library(compressed(image())))
            with self.assertRaisesRegex(ValueError, "_moe_C"):
                inspect_wheel(wheel, {"gfx936"})
            with ZipFile(wheel, "a") as z:
                z.writestr("vllm/_moe_C_stable_libtorch.abi3.so", library(image()))
            self.assertEqual(len(inspect_wheel(wheel, {"gfx936"})), 2)
            with self.assertRaisesRegex(ValueError, "missing.*gfx950"):
                inspect_wheel(wheel, {"gfx950"})
