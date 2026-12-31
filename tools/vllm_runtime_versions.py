# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Check the selected release without importing vLLM or initializing a device.

Run the CLI from a neutral directory with the service interpreter and environment.
For each repository supply a fresh extraction of `git archive <full SHA>` and
the wheel used for installation. The operator vouches for the archive/SHA pair.
The check covers Python sources and import origins, not native code, bytecode,
the integrity of the interpreter, or a later change to the serving environment.
"""

import argparse
from email.parser import BytesParser
import hashlib
from importlib import metadata, util
import json
from pathlib import Path
import re
import sys
from zipfile import BadZipFile, ZipFile

LINE_CARD = Path(__file__).resolve().parents[1] / "ci" / "line_card.json"
PLUGIN = "hcu-vllm-das-plugin"
ADAPTER = "hcu-adapter"


def check_versions(packages, *, require_plugin, target=None):
    """L1.5 replays an explicit manifest. Current release gates follow the line card."""
    if target is None:
        target = json.loads(LINE_CARD.read_text(encoding="utf-8"))["targets"]["vllm"]["version"]
    if not isinstance(target, str) or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", target):
        raise ValueError("invalid target vLLM release")
    if not isinstance(packages, dict):
        raise ValueError("missing runtime package inventory")
    # Vendor wheels carry a PEP 440 local build label, e.g. +dtk2610.torch2130.
    pattern = re.compile(re.escape(target) + r"(?:\+[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*)?")
    for name in ("vllm", PLUGIN):
        if name == PLUGIN and not require_plugin and name not in packages:
            continue
        version = packages.get(name)
        if not isinstance(version, str) or not pattern.fullmatch(version):
            raise ValueError(f"unexpected {name} version, expected {target}")


def _origin(dist, module):
    """Check import resolution independently of the selected dist-info."""
    spec = util.find_spec(module)
    root = Path(dist.locate_file("")).resolve()
    expected = root / module
    if module == "sitecustomize":
        expected = expected.with_suffix(".py")
    elif spec is not None:
        paths = [Path(p).resolve() for p in spec.submodule_search_locations or ()]
        if module == "triton_tmp_dir" and spec.origin is None and paths[:1] == [expected]:
            # A venv can precede the image's older copy of this namespace.
            # A later portion can still supply a module absent from the wheel.
            for other in paths[1:]:
                for path in other.rglob("*.py"):
                    if not (expected / path.relative_to(other)).is_file():
                        raise ValueError(f"extra {module} module: {path}")
            return [str(path) for path in paths]
        if paths != [expected]:
            raise ValueError(f"{module} search path {paths} differs from {expected}")
        expected /= "__init__.py"
    if not spec or not spec.origin or Path(spec.origin).resolve() != expected:
        raise ValueError(f"{module} import origin differs from {expected}")
    return str(expected)


def _python_files(root, modules):
    paths = {}
    for module in modules:
        base = root / module
        files = [base.with_suffix(".py")] if module == "sitecustomize" else base.rglob("*.py")
        for path in files:
            paths[path.relative_to(root).as_posix()] = path
    return paths


def _check_package(name, source, commit, wheel):
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError(f"{name}: expected full lowercase commit SHA")
    source, wheel = source.resolve(strict=True), wheel.resolve(strict=True)
    if (source / ".git").exists():
        raise ValueError(f"{name}: use a clean git archive extraction")
    dist = metadata.distribution(name)
    version = dist.version
    if not version:
        raise ValueError(f"{name}: missing distribution version")
    labels = re.split(r"[+._-]", version.lower())
    for label in labels:
        if label == "dirty" or (re.fullmatch("g[0-9a-f]+", label)
                                and (len(label) < 7 or not commit.startswith(label[1:]))):
            raise ValueError(f"{name}: build stamp {label} conflicts with {commit}")

    if name == ADAPTER:
        modules = ["hcu_adapter", "sitecustomize"]
        base = source
        release = (source / "packaging/hcu-adapter/VERSION").read_text().strip()
        if release.split("+")[0] != version.split("+")[0]:
            raise ValueError(f"{name}: version differs from source release {release}")
    else:
        modules = ["hcu_vllm_das", "triton_tmp_dir"]
        base = source / "adapter_extension/src"
    origins = {module: _origin(dist, module) for module in modules}
    installed = Path(dist.locate_file("")).resolve()
    if base == installed:
        raise ValueError(f"{name}: source and installation must be independent")
    sources = _python_files(base, modules)
    runtime = _python_files(installed, modules)
    with ZipFile(wheel) as archive:
        headers = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
        if len(headers) != 1:
            raise ValueError(f"{name}: expected one wheel METADATA")
        info = BytesParser().parsebytes(archive.read(headers[0]), headersonly=True)
        if (re.sub(r"[-_.]+", "-", info.get("Name", "").lower()) != name
                or info.get("Version") != version):
            raise ValueError(f"{name}: wheel metadata differs from installed {version}")
        names = [n for n in archive.namelist() if n.endswith(".py")]
        if len(names) != len(set(names)):
            raise ValueError(f"{name}: duplicate Python file in wheel")
        for label, files in (("wheel", names), ("runtime", runtime)):
            diff = sorted(set(sources) ^ set(files))
            if diff:
                raise ValueError(f"{name}: {label} Python file list differs: {diff[:5]}")
        for path in names:
            expected = sources[path].read_bytes()
            packaged = archive.read(path)
            if path == "hcu_vllm_das/version.py" and packaged != expected and "+" in version:
                # Some builds stamp only METADATA. build_hcu_wheel.sh also
                # replaces precisely one assignment in the temporary copy.
                release = version.split("+")[0]
                line = re.escape(f'__version__ = "{release}"'.encode())
                expected = re.sub(b"^" + line + b"$", f'__version__ = "{version}"'.encode(),
                                  expected, count=1, flags=re.MULTILINE)
            if packaged != expected:
                raise ValueError(f"{name}: wheel differs from source: {path}")
            if runtime[path].read_bytes() != packaged:
                raise ValueError(f"{name}: installed bytes differ: {runtime[path]}")
    return {
        "version": version, "commit": commit, "source": str(source),
        "wheel": str(wheel), "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
        "installed": str(installed), "origins": origins, "python_files": len(names),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("adapter", "plugin"):
        parser.add_argument(f"--{key}-source", type=Path, required=True)
        parser.add_argument(f"--{key}-commit", required=True)
        parser.add_argument(f"--{key}-wheel", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        vllm = metadata.distribution("vllm")
        check_versions({"vllm": vllm.version, PLUGIN: metadata.version(PLUGIN)},
                       require_plugin=True)
        result = {
            "python": sys.executable,
            "vllm": {"version": vllm.version, "origin": _origin(vllm, "vllm")},
            "adapter": _check_package(ADAPTER, args.adapter_source, args.adapter_commit,
                                      args.adapter_wheel),
            "plugin": _check_package(PLUGIN, args.plugin_source, args.plugin_commit,
                                     args.plugin_wheel),
        }
    except (OSError, ImportError, ValueError, BadZipFile) as exc:
        parser.error(str(exc))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
