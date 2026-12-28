# SPDX-License-Identifier: Apache-2.0
"""Reconcile the two IPC clients with their raw logs before publishing a pass."""
import json
from pathlib import PurePosixPath
import re

from tools.vllm_preload_reuse import clean_log, mappings, verify_reuse


def _option(command, name):
    if command.count(name) != 1:
        raise ValueError(f"missing or duplicate {name}")
    return command[command.index(name) + 1]


def validate_reuse(root, model_root, devices):
    try:
        report = json.loads((root / "summary.json").read_text(encoding="utf-8"))
        model = str(PurePosixPath(model_root) / "Qwen3-8B")
        arches = report["architectures"]
        if (report["verdict"] != "PASS" or report["tp"] != 2 or report["model"] != model
                or report["devices"] != devices.split(",") or len(report["devices"]) != 2
                or len(set(report["devices"])) != 2 or len(arches) != 2
                or arches[0] != arches[1] or not re.fullmatch(r"gfx[0-9a-f]+", arches[0])):
            raise ValueError("wrong TP2 model, devices or verdict")
        daemon, clients = report["daemon"], report["clients"]
        processes = [daemon, *clients]
        if (len(clients) != 2 or len({p["pid"] for p in processes}) != 3
                or any(type(p["pid"]) is not int or p["pid"] <= 0
                       or type(p["exit_code"]) is not int or p["exit_code"] not in (0, -15, 143)
                       or _option(p["command"], "-tp") != "2"
                       or _option(p["command"], "--dtype") != "bfloat16" for p in processes)):
            raise ValueError("expected one TP2 daemon and two independent, stopped TP2 clients")
        directory = _option(daemon["command"], "--weight-cache-socket-dir")
        paths, identities = report["sockets"], daemon["identities"]
        log = clean_log(root / "daemon.log")
        bindings = re.findall(r"Weight cache target daemon rank (\d+) serving on (\S+)", log)
        if (daemon["command"][:4] != ["vllm", "preload", "--model", model]
                or "Weight cache daemon READY: node 0/1 serving 2 daemon(s)" not in log
                or len(paths) != 2 or len(set(paths)) != 2
                or len(identities) != 2 or identities[0][:2] == identities[1][:2]
                or any(len(key) != 3 or any(type(v) is not int for v in key) for key in identities)
                or any(PurePosixPath(p).parent != PurePosixPath(directory) for p in paths)
                or sorted(bindings) != [(str(i), path) for i, path in enumerate(paths)]):
            raise ValueError("missing or mismatched daemon bindings")
        for index, client in enumerate(clients, 1):
            command = client["command"]
            config = json.loads(_option(command, "--model-loader-extra-config"))
            observed = mappings(clean_log(root / f"client{index}.log"))
            if (command[:3] != ["vllm", "serve", model]
                    or _option(command, "--load-format") != "ipc_cache"
                    or _option(command, "--served-model-name") != client["model"]
                    or client["model"] != f"ipc-{PurePosixPath(directory).name}-{index}"
                    or set(config) != {"socket_dir", "fallback"} or config["fallback"] is not False
                    or config["socket_dir"] != directory or client["ranks"] != observed
                    or client["answer"] not in ("4", "4.", "4!")):
                raise ValueError(f"client {index} did not prove native IPC reuse")
        verify_reuse(*clients)
    except (OSError, KeyError, ValueError, IndexError, TypeError, AttributeError) as error:
        return {"verdict": "FAIL", "items": {"preload-tp2-reuse": "FAIL"}, "error": str(error)}
    return {"verdict": "PASS", "items": {"preload-tp2-reuse": "PASS"},
            "devices": report["devices"], "architectures": report["architectures"]}
