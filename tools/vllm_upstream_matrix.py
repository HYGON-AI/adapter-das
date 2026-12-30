# SPDX-License-Identifier: Apache-2.0
"""Run the pinned single-HCU trials alongside the isolated TP2 preload tests."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from tools import vllm_upstream_gate as gate
from tools.vllm_gate_process import install_sigterm_handler, terminate_owned_group


def local_cpu_mask(devices, buses, allowed, pci_root):
    """Use physical HCU indices, including when HIP renumbers the selected pair."""
    rows = re.findall(r"(?:HCU|GPU)\[(\d+)\]\s*:\s*PCI Bus:\s*"
                      r"([0-9A-Fa-f]{4}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-7])(?=\s|$)", buses)
    permitted = sum(1 << cpu for cpu in allowed)
    mask = 0
    seen = set()
    for device in devices.split(","):
        addresses = [address.lower() for index, address in rows if index == device]
        if len(addresses) != 1 or addresses[0] in seen:
            raise ValueError(f"ambiguous or missing PCI address for HCU {device}")
        seen.add(addresses[0])
        raw = (pci_root / addresses[0] / "local_cpus").read_text().strip()
        if not re.fullmatch(r"[0-9a-fA-F]{1,8}(?:,[0-9a-fA-F]{8})*", raw):
            raise ValueError("invalid PCI local_cpus")
        local = int(raw.replace(",", ""), 16) & permitted
        if not local:
            raise ValueError(f"no permitted local CPU for HCU {device}")
        mask |= local
    return mask


def preload_affinity(devices):
    """Keep the TP2 launcher and its children local without changing other trials."""
    if not hasattr(os, "sched_getaffinity") or not shutil.which("taskset"):
        return [], "inherit (affinity unavailable)"
    try:
        table = subprocess.run(["rocm-smi", "--showbus"], check=True, timeout=15,
                               capture_output=True, text=True)
        mask = local_cpu_mask(devices, table.stdout, os.sched_getaffinity(0),
                              Path("/sys/bus/pci/devices"))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return [], f"inherit ({exc})"
    return ["taskset", hex(mask)], hex(mask)


def plan(single, pair, devices):
    gate.validate_manifest(single)
    gate.validate_manifest(pair)
    if (single.get("devices", 1) != 1 or pair.get("devices") != 2
            or (single["version"], single["commit"]) != (pair["version"], pair["commit"])):
        raise gate.GateError("expected single and TP2 manifests for the same upstream commit")
    # Validate node IDs, including automatically generated fallback names, across both lists.
    gate.validate_manifest({**single, "files": {**single["files"], **pair["files"]},
                            "cases": single["cases"] + pair["cases"]})
    ids = devices.split(",")
    if (len(ids) < 3 or len(ids) != len(set(ids)) or len(ids) - 2 > len(single["cases"])
            or any(not d.isascii() or not d.isdecimal() or str(int(d)) != d for d in ids)):
        raise gate.GateError("reserve distinct HCU IDs for single-card jobs and one TP2 pair")
    # Each fallback costs a second interpreter and stays on the original device.
    groups = [[] for _ in ids[:-2]]
    costs = [0] * len(groups)
    for case in sorted(single["cases"], key=lambda c: (c.get("check_fallback", False),
                                                       len(c["nodeids"])), reverse=True):
        i = costs.index(min(costs))
        groups[i].append(case)
        costs[i] += 1 + int(case.get("check_fallback", False))
    jobs = {f"part{i}": (ids[i], dict(single, cases=g)) for i, g in enumerate(groups)}
    jobs["tp2"] = (",".join(ids[-2:]), pair)
    return jobs


def summarize(jobs, output, codes):
    summary = {"layer": "L1.5", "framework": "vllm", "verdict": "FAIL", "items": {},
               "devices": {}, "errors": {}, "executions": 0, "distinct": 0}
    nodes = set()
    for name, (mask, manifest) in jobs.items():
        summary["devices"][name] = mask
        expected = {c["id"]: (c, e) for c, e in gate.trials(manifest["cases"], {})}
        items = dict.fromkeys(expected, "FAIL")
        worker_error = None
        try:
            report = json.loads((output / name / "summary.json").read_text(encoding="utf-8"))
            # Preflight can fail before the gate records the commit and runtime.
            worker_error = report.get("error")
            if (report["upstream_commit"] != manifest["commit"]
                    or not report["runtime"].get("core_sha256")
                    or summary.setdefault("runtime", report["runtime"]) != report["runtime"]
                    or set(report["cases"]) != set(expected) or set(report["items"]) != set(expected)):
                raise gate.GateError("incomplete execution or inconsistent runtime")
            summary["upstream_commit"] = manifest["commit"]
            for cid, (case, env) in expected.items():
                result = report["cases"][cid]
                check = gate.evaluate(case["nodeids"], result, result["returncode"])
                if (check["verdict"] == result["verdict"] == report["items"][cid] == "PASS"
                        and result["mode"] == case["mode"]
                        and result["custom_ops"] == env.get("VLLM_HCU_USE_CUSTOM_OPS")):
                    items[cid] = "PASS"
                    summary["executions"] += len(case["nodeids"])
                    nodes.update(case["nodeids"])
            if (codes.get(name) != 0 or worker_error
                    or report["verdict"] != "PASS" or "FAIL" in items.values()):
                raise gate.GateError("non-passing trials")
        except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
            summary["errors"][name] = str(worker_error or exc)
        summary["items"].update(items)
    summary["distinct"] = len(nodes)
    if not summary["errors"] and summary["items"]:
        summary["verdict"] = "PASS"
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--up-tree", type=Path, required=True)
    parser.add_argument("--model-root", action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--devices", required=True)
    args = parser.parse_args()
    for key in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        if os.environ.get(key, args.devices) != args.devices:
            parser.error(f"{key} must match the reservation")
    path = gate.DEFAULT_MANIFEST
    pair = path.with_name("vllm_l15_preload_tp2_v036.json")
    jobs = plan(json.loads(path.read_text()), json.loads(pair.read_text()), args.devices)
    subprocess.run([sys.executable, "-m", "tools.hcu_ci_preflight", "--devices", args.devices,
                    "--wait-for-release"], check=True)
    args.out.mkdir(parents=True, exist_ok=False)
    prefix, affinity = preload_affinity(jobs["tp2"][0])
    print(f"TP2 preload CPU affinity: {affinity}", flush=True)
    children = {}
    try:
        for name, (mask, manifest) in jobs.items():
            selection = args.out / f"{name}.json"
            gate.write_json(selection, manifest)
            command = [sys.executable, "-m", "tools.vllm_upstream_gate", "--manifest", selection,
                       "--up-tree", args.up_tree, "--out", args.out / name]
            for root in args.model_root:
                command.extend(["--model-root", root])
            env = dict(os.environ, HIP_VISIBLE_DEVICES=mask, CUDA_VISIBLE_DEVICES=mask)
            env.pop("VLLM_HCU_USE_CUSTOM_OPS", None)
            if name == "tp2":
                command = prefix + command
            children[name] = subprocess.Popen(command, env=env, start_new_session=True)
        codes = {name: child.wait() for name, child in children.items()}
    finally:
        for child in children.values():
            if child.poll() is None:
                terminate_owned_group(child, grace=15)
    summary = summarize(jobs, args.out, codes)
    summary["preload_cpu_affinity"] = affinity
    gate.write_json(args.out / "summary.json", summary)
    print(json.dumps(summary))
    return int(summary["verdict"] != "PASS")


if __name__ == "__main__":
    install_sigterm_handler()
    raise SystemExit(main())
