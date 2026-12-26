# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Verify per-process results, including ranks that did not produce a report."""

import argparse
import json
from pathlib import Path

from tools.vllm_readiness import FAMILIES, check_replay, config
from tools.vllm_upstream_gate import write_json


def summarize(suite, root):
    def load(name):
        try:
            data = json.loads((root / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) and data.get("verdict") == "PASS" else {}

    items = {}
    if suite == "vllm-comm":
        for flag in ("0", "1"):
            for rank in (0, 1):
                key = f"comm-{flag}/rank-{rank}"
                data = load(key + ".json")
                errors = data.get("max_abs_error")
                ok = (data.get("rank") == rank and data.get("master") == flag
                      and data.get("collectives") == "PASS"
                      and isinstance(errors, dict)
                      and set(errors) == {"bf16-8", "bf16-3", "fp8-8", "fp8-3"}
                      and all(type(v) in (int, float) and 0 <= v <= (0.10 if k.startswith("fp8") else 0)
                              for k, v in errors.items()))
                if flag == "1":
                    dcp = data.get("dcp_mtp_max_abs_error")
                    ok = (ok and isinstance(dcp, dict)
                          and set(dcp) == {f"{s}-{r}" for s in (0, 16) for r in range(4)}
                          and all(type(v) in (int, float) and 0 <= v <= 0.02
                                  for v in dcp.values()))
                items[key] = "PASS" if ok else "FAIL"
    else:
        for family in FAMILIES:
            eager, graph = [load(f"{family}-{mode}.json") for mode in ("eager", "graph")]
            ok = (eager.get("family") == graph.get("family") == family
                  and eager.get("mode") == "eager" and graph.get("mode") == "graph"
                  and eager.get("captures") == 0
                  and type(graph.get("captures")) is int and graph["captures"] > 0
                  and eager.get("config") == graph.get("config") == config(family)
                  and eager.get("vllm") and eager["vllm"] == graph.get("vllm")
                  and all(check_replay(data.get("token_ids"), data.get("replays"), is_graph,
                                       config(family)["vocab_size"])
                          for data, is_graph in ((eager, False), (graph, True)))
                  and eager["token_ids"] == graph["token_ids"])
            items[family] = "PASS" if ok else "FAIL"
    return {"suite": suite, "items": items, "verdict": "PASS" if set(items.values()) == {"PASS"} else "FAIL"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["vllm-readiness", "vllm-comm"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--worker-status", type=int, default=0)
    args = parser.parse_args()
    summary = summarize(args.suite, args.root)
    if args.worker_status:
        summary.update(worker_status=args.worker_status, verdict="FAIL")
    write_json(args.root / "summary.json", summary)
    print(summary)
    raise SystemExit(int(summary["verdict"] != "PASS"))
