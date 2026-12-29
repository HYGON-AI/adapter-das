# SPDX-License-Identifier: Apache-2.0
"""Run unchanged, pinned upstream tests against the installed DTK vLLM."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile

from tools.vllm_gate_process import install_sigterm_handler, terminate_owned_group

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "tests/manifests/vllm_l15_v036.json"


class GateError(ValueError):
    pass


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_manifest(data):
    if data.get("schema_version") != 1 or not re.fullmatch(r"\d+\.\d+\.\d+", data.get("version", "")):
        raise GateError("unsupported schema or vLLM version")
    if not re.fullmatch(r"[0-9a-f]{40}", data.get("commit", "")):
        raise GateError("an exact upstream commit is required")
    devices = data.get("devices", 1)
    if type(devices) is not int or devices not in (1, 2):
        raise GateError("upstream gate requires one or two devices")
    files, cases = data.get("files", {}), data.get("cases", [])
    if not files or not cases:
        raise GateError("empty source binding or case selection")
    for name, digest in files.items():
        path = PurePosixPath(name)
        if (not name.startswith("tests/") and name != "pyproject.toml") or ".." in path.parts or "\\" in name:
            raise GateError(f"unsafe test source: {name}")
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise GateError(f"missing SHA256 for {name}")
    ids, nodes = set(), set()
    for case in cases:
        cid = case.get("id", "")
        selected = case.get("nodeids", [])
        timeout = case.get("timeout", 0)
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", cid) or cid in ids:
            raise GateError("invalid or duplicate case id")
        if case.get("mode") not in ("observe", "blocking") or not isinstance(timeout, int) or not 1 <= timeout <= 3600:
            raise GateError(f"invalid mode or timeout: {cid}")
        if not selected:
            raise GateError(f"no test nodes: {cid}")
        for node in selected:
            if not isinstance(node, str) or not node.startswith("tests/") or "::" not in node or node.split("::", 1)[0] not in files or node in nodes:
                raise GateError(f"unsafe, unbound or duplicate nodeid: {node!r}")
            nodes.add(node)
        if not isinstance(case.get("check_fallback", False), bool):
            raise GateError(f"invalid check_fallback: {cid}")
        ids.add(cid)
        if case.get("check_fallback"):
            if cid + "-fallback" in ids:
                raise GateError(f"duplicate fallback id: {cid}")
            ids.add(cid + "-fallback")
    return data


def evaluate(expected, report, returncode):
    if not isinstance(report, dict):
        report = {}
    collected = report.get("collected", [])
    results = report.get("results", {})
    if not isinstance(collected, list) or any(not isinstance(node, str) for node in collected):
        collected = []
    if not isinstance(results, dict):
        results = {}
    reasons = []
    if not expected or sorted(collected) != sorted(expected):
        reasons.append("exact collected nodeids do not match selection")
    if set(results) != set(expected) or any(results.get(node) != "PASS" for node in expected):
        reasons.append("missing, unexpected, skipped or non-passing test results")
    if returncode != 0 or report.get("errors"):
        reasons.append(f"pytest returncode={returncode}; errors={report.get('errors', [])}")
    return {"verdict": "FAIL" if reasons else "PASS", "reasons": reasons,
            "results": results, "collected": collected}


def check_sources(data, upstream):
    upstream = Path(upstream).resolve()
    git = ["git", "-c", f"safe.directory={upstream}", "-C", str(upstream)]
    sha = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if sha != data["commit"]:
        raise GateError(f"upstream commit drift: {sha}")
    if subprocess.run([*git, "diff", "--no-ext-diff", "--quiet", "HEAD", "--", "tests", "pyproject.toml"]).returncode:
        raise GateError("upstream test or configuration tree is modified")
    tracked = set(subprocess.check_output([*git, "ls-files", "--", "tests"], text=True).splitlines())
    if any(path.relative_to(upstream).as_posix() not in tracked for path in (upstream/"tests").rglob("*.py")):
        raise GateError("untracked Python source in upstream tests")
    for name, expected in data["files"].items():
        path = (upstream / name).resolve()
        if not path.is_relative_to(upstream) or not path.is_file():
            raise GateError(f"missing or escaped upstream file: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise GateError(f"upstream file drift: {name}")


def execute(command, cwd, env, log, timeout):
    process = subprocess.Popen(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=os.name == "posix")
    try:
        return process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        return 124
    finally:
        terminate_owned_group(process)


def runtime_inventory(version, env, out, devices=1):
    script = """
import hashlib, importlib.metadata as m, importlib.util as u, json
from pathlib import Path
version = %r
if version == "0.36.0":
    # tests/conftest.py imports this even during collection. Probe in the
    # same child environment as the installed Core before starting any cases.
    try:
        from tblib import pickling_support
    except ImportError as exc:
        raise SystemExit(f"vLLM conftest requires tblib.pickling_support ({exc})")
dist = m.distribution('vllm')
origin = Path(u.find_spec('vllm').origin).resolve()
owned = Path(dist.locate_file('vllm/__init__.py')).resolve()
assert origin == owned, (origin, owned)
assert dist.version.split('+')[0] == version, dist.version
rows = {}
for name in ('vllm', 'hcu-adapter', 'sgl-kernel', 'hcu-vllm-das-plugin', 'torch', 'triton'):
    try: rows[name] = m.version(name)
    except m.PackageNotFoundError: rows[name] = None
import torch
assert torch.version.hip and torch.cuda.device_count() == %d, 'visible HCU count must match the manifest'
props = torch.cuda.get_device_properties(0)
print(json.dumps(dict(packages=rows, core_origin=str(origin),
    core_sha256=hashlib.sha256(origin.read_bytes()).hexdigest(), architecture=props.gcnArchName)))
""" % (version, devices)
    result = subprocess.run([sys.executable, "-c", script], env={**env, "HCU_ADAPTER_HOST": "none"},
                            cwd=out, capture_output=True, text=True, timeout=120)
    (out / "inventory.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        if "vLLM conftest requires tblib.pickling_support" in result.stderr:
            raise GateError("install tblib for vLLM L1.5 with python -m pip install --no-deps tblib")
        raise GateError("installed runtime inventory failed; see inventory.log")
    try:
        return json.loads(result.stdout.strip())
    except ValueError as exc:
        raise GateError("invalid runtime inventory") from exc


def execution_environment(view):
    env = {**os.environ, "HCU_ADAPTER_HOST": "vllm", "VLLM_PLUGINS": "hcu_adapter",
           "PYTHONPATH": os.pathsep.join((str(ROOT), str(view))), "PYTEST_ADDOPTS": ""}
    if "HIP_VISIBLE_DEVICES" in env:
        env["CUDA_VISIBLE_DEVICES"] = env["HIP_VISIBLE_DEVICES"]
    return env


@contextmanager
def preload_environment(case, env):
    """Keep the runner's scratch mount, but shorten paths seen by AF_UNIX."""
    root = env.get("TMPDIR") or tempfile.gettempdir()
    # The upstream fixture adds vllm_ipc_<random>/ and a device-specific
    # socket name. Linux sockaddr_un.sun_path includes the terminating NUL.
    suffix = "/vllm_ipc_XXXXXXXX/vllm_weight_cache_" + "0" * 32 + "_draft.sock"
    if (not sys.platform.startswith("linux")
            or not any(node.startswith("tests/model_executor/model_loader/test_weight_cache.py::")
                       for node in case["nodeids"])
            or len(os.fsencode(os.path.abspath(root) + suffix)) < 108):
        yield env
        return
    # A private alias survives until all pytest descendants have exited.
    # Keep the source checkout, report paths and the parent environment intact.
    with tempfile.TemporaryDirectory(prefix="pc", dir="/tmp") as directory:
        alias = Path(directory) / "t"
        alias.symlink_to(Path(root).absolute(), target_is_directory=True)
        yield {**env, "TMPDIR": str(alias)}


def trials(cases, env):
    """Paired checks use separate processes and the same upstream assertions."""
    for case in cases:
        if not case.get("check_fallback"):
            yield case, env
            continue
        default = env.copy()
        default.pop("VLLM_HCU_USE_CUSTOM_OPS", None)
        yield case, default
        yield {**case, "id": case["id"] + "-fallback"}, {
            **default, "VLLM_HCU_USE_CUSTOM_OPS": "0",
        }


def expose_model_configs(view, root, *, preload=False):
    """Allow Core to check local shards referenced by its model indexes."""
    if root is None:
        return {}
    roots = root if isinstance(root, (tuple, list)) else [root]
    layouts = {}
    paths = ("facebook/opt-125m",) if preload else (
        "facebook/opt-125m", "Qwen/Qwen3-0.6B", "Qwen/Qwen3.5-0.8B",
    )
    for relative in paths:
        # Prefer an exact Hub layout. Some HCU model mounts drop the
        # namespace and some have an extra directory named like the model.
        name = Path(relative).name
        choices = (relative, f"{relative}/{name}", name, f"{name}/{name}")
        match = next(((i, path) for i, base in enumerate(roots) for path in choices
                      if (base / path / "config.json").is_file()), None)
        if match is None:
            continue
        index, layout = match
        # A checkpoint and its shards must always come from the same mount.
        src = roots[index] / layout
        layouts[relative] = layout if len(roots) == 1 else f"root[{index}]/{layout}"
        dest = view / relative
        dest.mkdir(parents=True)
        for path in src.iterdir():
            if path.is_file() and path.suffix in (".json", ".txt", ".safetensors", ".bin"):
                (dest / path.name).symlink_to(path.resolve())
    return layouts


def run(data, upstream, output, *, collect_only=False, model_root=None):
    validate_manifest(data)
    upstream, output = Path(upstream).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = {"layer": "L1.5", "framework": "vllm", "items": {}, "cases": {}, "verdict": "FAIL"}
    try:
        check_sources(data, upstream)
        with tempfile.TemporaryDirectory(prefix="vllm-upstream-view-") as temporary:
            view = Path(temporary)
            # Expose fixtures without exposing upstream/vllm on sys.path.
            (view / "tests").symlink_to(upstream / "tests", target_is_directory=True)
            summary["local_models"] = expose_model_configs(
                view, model_root, preload=data.get("devices") == 2
            )
            env = execution_environment(view)
            inventory = runtime_inventory(data["version"], env, output, data.get("devices", 1))
            summary["runtime"] = inventory
            summary["upstream_commit"] = data["commit"]
            for case, trial_env in trials(data["cases"], env):
                cid = case["id"]
                report = output / f"{cid}.json"
                report.unlink(missing_ok=True)
                command = [sys.executable, "-m", "pytest", "--import-mode=importlib",
                           "--rootdir=" + str(view), "-c", str(upstream / "pyproject.toml"),
                           "-p", "tools.vllm_gate_pytest",
                           "--hcu-report=" + str(report), "--hcu-core-origin=" + inventory["core_origin"],
                           "--junitxml=" + str(output / f"{cid}.xml"), "-q", "-rs", *case["nodeids"]]
                if collect_only:
                    command.append("--collect-only")
                with (output / f"{cid}.log").open("w", encoding="utf-8") as log, \
                        preload_environment(case, trial_env) as child_env:
                    rc = execute(command, view, child_env, log, case["timeout"])
                try:
                    observed = json.loads(report.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    observed = {}
                value = evaluate(case["nodeids"], observed, rc)
                if collect_only:
                    value["verdict"] = "COLLECTED" if (rc == 0 and not observed.get("errors") and
                        sorted(observed.get("collected", [])) == sorted(case["nodeids"])) else "FAIL"
                value.update(command=command, mode=case["mode"], returncode=rc,
                             custom_ops=trial_env.get("VLLM_HCU_USE_CUSTOM_OPS"))
                summary["cases"][cid] = value
                summary["items"][cid] = value["verdict"]
                print(f"VLLM-L15: {cid} {value['verdict']} mode={case['mode']}", flush=True)
            check_sources(data, upstream)
            summary["verdict"] = ("PASS" if all(v == "PASS" for v in summary["items"].values()) else
                                  "COLLECTED" if collect_only and all(v == "COLLECTED" for v in summary["items"].values()) else "FAIL")
    except (GateError, OSError, subprocess.SubprocessError) as exc:
        summary["error"] = str(exc)
    finally:
        write_json(output / "summary.json", summary)
    # Observe changes exit status only; the artifact never calls a red case green.
    failed_blocking = any(
        result["mode"] == "blocking" and result["verdict"] == "FAIL"
        for result in summary["cases"].values()
    )
    return int(bool(summary.get("error")) or failed_blocking)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model-root", type=Path, action="append",
                        help="local model mount, repeat in priority order for split fixtures")
    parser.add_argument("--up-tree", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/vllm-l15"))
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args(argv)
    data = json.loads(args.manifest.read_text(encoding="utf-8"))
    return run(data, args.up_tree, args.out, collect_only=args.collect_only, model_root=args.model_root)


if __name__ == "__main__":
    install_sigterm_handler()
    raise SystemExit(main())
