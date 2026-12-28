# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Replay and verify default graph regressions on a reserved pair of HCUs."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

from ci.vllm_kv_report import MANIFEST
from tools import vllm_model_suite as suite

# The acceptance matrix must not come from the runtime capability being tested.
LANES = {
    "gfx936": ("fp8_e5m2", ("q3-w8a8-tp2-flash", "q3-w8a8-tp2-triton")),
    "gfx938": ("fp8_e4m3", ("glm47-fp8-tp2", "glm47-fp8-tp2-rust")),
}
ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, subprocess.SubprocessError)


def _devices(mask):
    if not re.fullmatch(r"(?:0|[1-9]\d*),(?:0|[1-9]\d*)", mask) or len(set(mask.split(","))) != 2:
        raise ValueError("reserve two distinct HCU device IDs")
    return list(map(int, mask.split(",")))


def _read(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected an object in {path.name}")
    return data


def _check_versions(packages):
    for name in ("vllm", "hcu-vllm-das-plugin"):
        if packages[name].split("+")[0] != "0.36.0":
            raise ValueError(f"unexpected {name} version")


def _plugin_sources():
    """Identify the importable Python implementation even for same-version rebuilds."""
    spec = importlib.util.find_spec("hcu_vllm_das")
    if spec is None or not spec.origin:
        raise ValueError("cannot locate installed hcu_vllm_das")
    root = Path(spec.origin).resolve().parent
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*.py")}


def _plugin_digest(files):
    if "__init__.py" not in files:
        raise ValueError("missing Plugin source inventory")
    digest = hashlib.sha256()
    for path, sha in sorted(files.items()):
        if not path.endswith(".py") or not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise ValueError("invalid Plugin source inventory")
        digest.update(path.encode("utf-8") + b"\0" + bytes.fromhex(sha))
    return {"files": len(files), "sha256": digest.hexdigest()}


def _arm(folder, case, arch, devices, kv, version):
    eager = folder.name == "eager"
    run = _read(folder / "result.json")
    alias, path, command = run["served_model_name"], run["model_path"], run["command"]
    config = dict(case, eager=eager, verify_graphs=True, kv_cache_dtype=kv)
    expected = suite.server_argv(config, path, command[command.index("--port") + 1], alias)
    if (run["id"] != case["id"] or Path(path).name != case["path"] or command != expected
            or not re.fullmatch(r"ci-" + re.escape(case["id"]) + r"-[0-9a-f]{32}", alias)
            or run["devices"] != devices or run["architectures"] != [arch, arch]
            or run["requested_kv_cache_dtype"] != "fp8" or run["kv_cache_dtype"] != kv
            or run["weight_format"] != case["expected_weight_format"] or run["fp8_weights"] is not False
            or run["tp"] != 2 or run["workers"] != 2
            or run["enable_expert_parallel"] is not case.get("enable_expert_parallel", False)
            or run["rust_requested"] is not case["rust"]):
        raise ValueError(f"{folder.name} launch, placement or precision mismatch")

    raw = (folder / "server.log").read_bytes()
    log = raw.decode(errors="replace")
    if suite.runtime_evidence(config, log, {}) != run["runtime"]:
        raise ValueError("inconsistent engine evidence")
    # The layer inventory distinguishes the installed backend from the requested
    # CLI and from the separate prefill backend reported by the MLA selector.
    layers = re.findall(r"\battention\s*\|\s*[1-9]\d*\s*\|\s*(\w+)\s+\[kv_cache=(\w+)\]", log)
    if set(layers) != {(case["attention_backend"], kv)}:
        raise ValueError("missing or inconsistent attention implementation")
    engines = [line for line in log.splitlines() if "Initializing a V1 LLM engine" in line]
    required = (f"Initializing a V1 LLM engine (v{version}) with config: model={path!r},",
                f"served_model_name={alias},", "tensor_parallel_size=2,", f"enforce_eager={eager},")
    if not engines or any(field not in line for line in engines for field in required):
        raise ValueError("inconsistent model, TP or eager mode")
    if case.get("mtp"):
        stats = run["speculation"]
        positions = stats["accepted_by_position"]
        if (run["gates"]["MTP"] != "PASS" or len(positions) != case["mtp"]
                or stats["draft_tokens"] != case["mtp"] * stats["drafts"]
                or any(type(n) is not int or not 0 <= n <= stats["drafts"] for n in positions)
                or not 0 < sum(positions) == stats["accepted_tokens"]
                or not all("SpeculativeConfig(method='mtp'" in line and "num_spec_tokens=3)" in line
                           for line in engines)):
            raise ValueError("missing MTP3 activity")
    inputs = suite._probe_inputs(run)
    if (run["gates"]["sampling"] != "PASS" or run["gates"]["probe-logprobs"] != "PASS"
            or run["sampling"] != suite.sampling_expectations() or inputs is None):
        raise ValueError("incomplete sampling or probe receipts")
    if not eager:
        window = suite.recheck_probe_window(raw, run.get("probe_graph_window"))
        if (window.get("source") == "worker_dispatch") != case["rust"]:
            raise ValueError("unexpected probe dispatch source")
        # These lanes send independent short requests, each shorter than a KV
        # block. Compare actual *unpadded* token counts, never a fixed bucket.
        prompts = Counter(size for _, size in inputs)
        prefills = Counter()
        for row in window["batches"]:
            if row["mode"] == "PIECEWISE":
                prefills[row["tokens"]] += row["count"]
        if window["verdict"] != "PASS" or prefills != prompts:
            raise ValueError("probe window lacks matching prefill and decode evidence")
        # The log may contain additional post-probe dispatches. Require both the
        # frozen G5 window and the captured service to have used both graph modes.
        recorded = run["graphs"]["dispatches"]
        actual = suite.graph_evidence(log)
        if (run["gates"]["G5-graph"] != "PASS" or actual["verdict"] != "PASS"
                or any(not 0 < recorded[m] <= actual["dispatches"][m] for m in ("FULL", "PIECEWISE"))):
            raise ValueError("incomplete FULL and PIECEWISE dispatch evidence")
    return run


def _collect(root, arch, devices):
    kv, ids = LANES[arch]
    cases = {m["id"]: m for m in suite.load_models(MANIFEST)}
    paired = root / "paired"
    summary = _read(paired / "summary.json")
    if (set(summary["items"]) != set(ids) or set(summary["models"]) != set(ids)
            or summary.get("probe_logprobs") is not True
            or {"performance_mode", "compilation_config", "kernel_config", "hf_overrides"} & summary.keys()):
        raise ValueError("missing or unexpected G5 cases")
    packages = summary["packages"]
    _check_versions(packages)
    results = []
    checkpoints = set()
    for mid in ids:
        entry = {"id": mid, "verdict": "FAIL"}
        results.append(entry)
        try:
            eager, graph = [_arm(paired / mid / arm, cases[mid], arch, devices, kv, packages["vllm"])
                            for arm in ("eager", "default")]
            if eager["served_model_name"] == graph["served_model_name"]:
                raise ValueError("reused launch receipt")
            for run in (eager, graph):
                checkpoints.add((run["model_path"], run["model_config_sha256"]))
            pair = suite.compare_graphs(eager, graph)
            saved = _read(paired / mid / "result.json")
            if (pair.get("same_probe_inputs") is not True or "top5_diagnostics" not in pair
                    or saved != dict(pair, probe_logprobs=True)
                    or summary["items"][mid] != pair["verdict"] or summary["models"][mid] != pair["gates"]):
                raise ValueError("incomplete or inconsistent graph comparison")
            entry.update(verdict=pair["verdict"], gates=pair["gates"], dispatches=pair["graphs"]["dispatches"],
                         probe_graph_window=graph["probe_graph_window"],
                         token_differences=pair["token_differences"], top5=pair["top5_diagnostics"])
        except ERRORS as exc:
            entry["error"] = str(exc)
    ok = len(checkpoints) == 1 and summary["verdict"] == "PASS" and all(c["verdict"] == "PASS" for c in results)
    report = dict(arch=arch, devices=devices, kv_cache_dtype=kv, packages=packages,
                  plugin_python=_plugin_digest(_read(paired / "plugin-python.json")),
                  cases=results, verdict="PASS" if ok else "FAIL")
    if len(checkpoints) > 1:
        report["error"] = "different checkpoint paths or configurations"
    return report


def verify_report(root, arch, devices):
    """Recompute the verdict from both launches of both cases at workflow handoff."""
    try:
        report = _collect(root, arch, _devices(devices))
        if _read(root / "g5.json") != report:
            raise ValueError("G5 report differs from paired evidence")
        return report
    except ERRORS as exc:
        raise ValueError(f"cannot verify G5 evidence: {exc}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=LANES, required=True)
    parser.add_argument("--devices", required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    dest, paired = args.out / "g5.json", args.out / "paired"
    if dest.exists() or paired.exists():
        parser.error("use a fresh G5 output directory")
    paired.mkdir(parents=True)
    report = {"arch": args.arch, "verdict": "FAIL", "cases": []}
    try:
        devices = _devices(args.devices)
        _check_versions({name: importlib.metadata.version(name) for name in ("vllm", "hcu-vllm-das-plugin")})
        arches = suite._device_arches({"HIP_VISIBLE_DEVICES": args.devices, "CUDA_VISIBLE_DEVICES": args.devices})
        if arches != [args.arch, args.arch]:
            raise ValueError(f"expected two {args.arch} devices, got {arches}")
        sources = _plugin_sources()
        suite.write_json(paired / "plugin-python.json", sources)
        rc = suite.main([*LANES[args.arch][1], "--manifest", str(MANIFEST), "--devices", args.devices,
                         "--model-root", str(args.model_root), "--out", str(paired),
                         "--compare-graphs", "--probe-logprobs"])
        if sources != _plugin_sources():
            raise ValueError("Plugin sources changed during the G5 run")
        report = _collect(args.out, args.arch, devices)
        if rc and report["verdict"] != "FAIL":
            report.update(verdict="FAIL", error="model suite exited unsuccessfully")
    except (*ERRORS, importlib.metadata.PackageNotFoundError) as exc:
        report["error"] = str(exc)
    suite.write_json(dest, report)
    print(json.dumps(report))
    return int(report["verdict"] != "PASS")


if __name__ == "__main__":
    suite.install_sigterm_handler()
    raise SystemExit(main())
