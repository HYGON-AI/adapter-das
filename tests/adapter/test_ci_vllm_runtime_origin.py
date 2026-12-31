# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the origin CLI using temporary import paths and wheels."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

from tools import vllm_runtime_versions as runtime


class RuntimeOrigin(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.site = self.root / "site"
        self.args = []
        self.release = json.loads(runtime.LINE_CARD.read_text())["targets"]["vllm"]["version"]
        self.install("vllm", self.release + "+dtk", {"vllm/__init__.py": b"raise RuntimeError"})
        self.adapter = {
            "hcu_adapter/__init__.py": b"raise RuntimeError",
            "hcu_adapter/infra/hook.py": b"active = True\n",
            "sitecustomize.py": b"# bootstrap\n",
        }
        self.plugin = {
            "hcu_vllm_das/__init__.py": b"raise RuntimeError",
            "hcu_vllm_das/version.py": f'__version__ = "{self.release}"\n'.encode(),
            "triton_tmp_dir/kernel.py": b"# kernel\n",
        }
        self.write(self.root / "adapter/packaging/hcu-adapter/VERSION", b"1.2.3+hcu.dev0")
        self.prepare("adapter", runtime.ADAPTER, "1.2.3+hcu.123.gabcdef", self.adapter,
                     "abcdef" + "0" * 34)
        self.prepare("plugin", runtime.PLUGIN, self.release, self.plugin, "b" * 40)

    @staticmethod
    def write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def install(self, name, version, files):
        header = f"{name.replace('-', '_')}-{version}.dist-info/METADATA"
        members = {**files, header: f"Name: {name}\nVersion: {version}\n".encode()}
        wheel = self.root / f"{name}.whl"
        with ZipFile(wheel, "w") as archive:
            for path, data in members.items():
                archive.writestr(path, data)
                self.write(self.site / path, data)
        return wheel

    def prepare(self, kind, name, version, files, commit):
        root = self.root / kind
        base = root if kind == "adapter" else root / "adapter_extension/src"
        for path, data in files.items():
            self.write(base / path, data)
        wheel = self.install(name, version, files)
        self.args.extend([f"--{kind}-source", str(root), f"--{kind}-commit", commit,
                          f"--{kind}-wheel", str(wheel)])

    def run_cli(self, error=None):
        # -S keeps host packages and any real sitecustomize out of the test.
        paths = os.pathsep.join(map(str, [self.root / "shadow", self.site, self.root / "image"]))
        proc = subprocess.run(
            [sys.executable, "-B", "-S", runtime.__file__, *self.args], cwd=self.root,
            env={**os.environ, "PYTHONPATH": paths}, capture_output=True, text=True,
        )
        if error:
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(error, proc.stderr)
            self.assertEqual(proc.stdout, "")
            return
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    def test_reports_both_archives_and_effective_paths_without_importing(self):
        report = self.run_cli()
        self.assertEqual(report["vllm"]["version"], self.release + "+dtk")
        for key, name in (("adapter", runtime.ADAPTER), ("plugin", runtime.PLUGIN)):
            row = report[key]
            self.assertEqual(row["python_files"], 3)
            self.assertEqual(row["commit"], self.args[self.args.index(f"--{key}-commit") + 1])
            wheel = self.root / f"{name}.whl"
            self.assertEqual(row["wheel_sha256"], hashlib.sha256(wheel.read_bytes()).hexdigest())
            self.assertEqual(Path(row["installed"]), self.site)
        self.assertEqual(Path(report["plugin"]["origins"]["hcu_vllm_das"]),
                         self.site / "hcu_vllm_das/__init__.py")

    def test_rejects_identical_but_shadowed_sources(self):
        for path, data in (("hcu_adapter/__init__.py", self.adapter["hcu_adapter/__init__.py"]),
                           ("sitecustomize.py", self.adapter["sitecustomize.py"]),
                           ("triton_tmp_dir/kernel.py", self.plugin["triton_tmp_dir/kernel.py"])):
            with self.subTest(path=path):
                shadow = self.root / "shadow" / path
                self.write(shadow, data)
                self.run_cli(path.split("/")[0].removesuffix(".py"))
                shadow.unlink()

    def test_rejects_stale_extra_and_missing_installed_files(self):
        target = self.site / "hcu_adapter/infra/hook.py"
        target.write_bytes(b"active = False\n")
        self.run_cli("installed bytes differ")
        target.unlink()
        self.run_cli("runtime Python file list differs")
        target.write_bytes(self.adapter["hcu_adapter/infra/hook.py"])
        self.write(self.site / "hcu_vllm_das/stale.py", b"")
        self.run_cli("stale.py")

    def test_namespace_allows_lower_priority_copies_but_not_extra_imports(self):
        base = self.root / "image/triton_tmp_dir"
        self.write(base / "kernel.py", b"old copy")
        paths = self.run_cli()["plugin"]["origins"]["triton_tmp_dir"]
        self.assertEqual(paths, [str(self.site / "triton_tmp_dir"), str(base)])
        self.write(base / "extra.py", b"old only")
        self.run_cli("extra triton_tmp_dir")

    def test_wrong_wheel_and_matching_installation_same_version(self):
        self.install(runtime.PLUGIN, self.release, {**self.plugin, "triton_tmp_dir/kernel.py": b"old"})
        self.run_cli("wheel differs from source")
        self.install(runtime.PLUGIN, self.release, {**self.plugin, "orphan.py": b""})
        self.run_cli("wheel Python file list differs")

    def test_wrong_stamp_incomplete_sha_and_missing_input(self):
        self.args[3] = "0" * 40
        self.run_cli("build stamp")
        self.args[3] = "abcdef"
        self.run_cli("full lowercase commit SHA")
        self.args = self.args[:-2]
        self.run_cli("--plugin-wheel")

    def test_wrong_wheel_distribution(self):
        self.args[-1] = self.args[5]
        self.run_cli("wheel metadata")

    def test_plugin_build_stamp_only_changes_version_line(self):
        (self.site / f"hcu_vllm_das_plugin-{self.release}.dist-info/METADATA").unlink()
        (self.site / f"hcu_vllm_das_plugin-{self.release}.dist-info").rmdir()
        version = self.release + "+hcu.123.gbbbbbb"
        self.install(runtime.PLUGIN, version, self.plugin)
        self.assertEqual(self.run_cli()["plugin"]["version"], version)
        self.plugin["hcu_vllm_das/version.py"] = f'__version__ = "{version}"\n'.encode()
        self.install(runtime.PLUGIN, version, self.plugin)
        self.assertEqual(self.run_cli()["plugin"]["version"], version)
        self.plugin["hcu_vllm_das/version.py"] += b"# extra change\n"
        self.install(runtime.PLUGIN, version, self.plugin)
        self.run_cli("wheel differs from source")


if __name__ == "__main__":
    unittest.main()
