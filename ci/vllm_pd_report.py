# SPDX-License-Identifier: Apache-2.0
"""Check a paired PCP8/DP8 Mooncake DSpark5 run offline.

python -m ci.vllm_pd_report PD.json EvalScope.json --arch gfx938 \
  --adapter "$RUNTIME_ADAPTER" --plugin "$RUNTIME_PLUGIN" --core "$VLLM_VERSION"

Pin the deployed commits independently of the checkout running this validator.
Use --adapter-tools for a separate tools revision and --capture-tokens N only
for the controlled arm. --historical checks legacy reports without qualifying CI.
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import shlex

from tools import vllm_mooncake_probe as probe
from tools.vllm_evalscope import TASKS
from tools.vllm_pd_checkpoint import compare


RANKS = set(map(str, range(8)))
SIDES = ("prefill", "decode")
WIDTH = 5
AXES = {"pcp": "prefill-context", "dp": "data", "tp": "tensor",
        "pp": "pipeline", "dcp": "decode-context"}


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _integer(value, minimum=0):
    _require(type(value) is int and value >= minimum, f"expected integer >= {minimum}")
    return value


def _json(data):
    def unique(pairs):
        obj = dict(pairs)
        _require(len(obj) == len(pairs), "duplicate JSON field")
        return obj

    return json.loads(data, object_pairs_hook=unique)


def _check_node_labels(node, arch, tools_sha):
    # Older collectors recorded both labels only at the report root.
    for field, expected in (("architecture", arch), ("adapter_tools", tools_sha)):
        if field in node:
            _require(node[field] == expected, f"node {field} mismatch")


def _check_tool_probes(receipts):
    _require(isinstance(receipts, list) and len(receipts) == 2, "expected direct and proxy tool probes")
    for route, row in zip(("direct", "proxy"), receipts):
        _require(isinstance(row, dict) and row.get("tool_ok") is True and row.get("structured_ok") is True
                 and row.get("finish_reason") == "tool_calls"
                 and _integer(row.get("tool_call_count")) == 1
                 and _integer(row.get("matching_call_count")) == 1, f"invalid {route} tool probe")


def _identity(pd, args, digest):
    _require(pd["architecture"] == args.arch, "wrong architecture")
    runtime = pd["runtime"]
    tools = args.adapter_tools or args.adapter
    pattern = r"[0-9a-f]{7,40}" if args.historical else r"[0-9a-f]{40}"
    for label, observed, expected in (
        ("adapter", runtime["adapter"], args.adapter),
        ("plugin", runtime["plugin"], args.plugin),
        ("adapter_tools", pd["adapter_tools"], tools),
    ):
        _require(re.fullmatch(pattern, expected) and observed == expected, f"{label} revision mismatch")
    _require(runtime["core"] == args.core and args.core.split("+")[0] == "0.36.0", "Core mismatch")
    _require(pd["humaneval_file"] == args.evalscope.name, "EvalScope filename mismatch")
    if not args.historical or "humaneval_sha256" in pd:
        _require(pd["humaneval_sha256"] == digest, "EvalScope digest mismatch")
    nodes = [pd[side] for side in SIDES]
    if not args.historical or any("node_id" in node for node in nodes):
        ids = {node["node_id"] for node in nodes}
        _require(len(ids) == 2 and all(re.fullmatch(r"[0-9a-f]{64}", n) for n in ids),
                 "expected distinct host identifiers")
    for node in nodes:
        _check_node_labels(node, args.arch, tools)
        if not args.historical or "device_count" in node:
            _require(_integer(node["device_count"]) == 8, "expected eight devices per node")
        if not args.historical or "runtime" in node:
            _require(node["runtime"] == runtime, "mixed node runtime")
        if "packages" in node:
            _require(node["packages"]["vllm"] == runtime["core"], "installed vLLM mismatch")
    scans = [node.get("current_scan", node.get("ready")) for node in nodes]
    compare(*scans)
    if any("prior_full_scan" in node for node in nodes):
        prior = [node["prior_full_scan"] for node in nodes]
        compare(*prior)
        _require(prior[0]["mode"] == "full", "missing full checkpoint scan")
        for scan, full in zip(scans, prior):
            _require(all(full[k] == v for k, v in scan.items() if k != "mode"),
                     "current checkpoint differs from full scan")
    elif scans[0]["mode"] != "full":
        left, right = (node["shards_hash"] for node in nodes)
        _require(left == right and re.fullmatch(r"[0-9a-f]{64}", left), "shard digest mismatch")


def _serve_options(argv):
    # Only accept complete option names for this profile. Core accepts unique
    # abbreviations, YAML and dotted overrides that cannot safely be ignored.
    aliases = {f"-{axis}": f"--{name}-parallel-size" for axis, name in AXES.items()}
    aliases.update({"-ep": "--enable-expert-parallel", "-sc": "--speculative-config", "-cc": "--compilation-config",
                    "-q": "--quantization", "-asc": "--api-server-count"})
    flags = {
        "--enforce-eager", "--enable-expert-parallel", "--enable-layer-split", "--cudagraph-metrics",
        "--language-model-only", "--enable-auto-tool-choice", "--trust-remote-code", "--numa-bind",
        "--enable-prefix-caching", "--no-enable-prefix-caching", "--disable-custom-all-reduce",
        "--enable-log-requests", "--no-enable-log-requests",
        "--async-scheduling", "--no-async-scheduling", "--enable-chunked-prefill", "--no-enable-chunked-prefill",
    }
    values = set(aliases.values()) | {
        "--served-model-name", "--all2all-backend", "--moe-backend", "--kv-transfer-config",
        "--host", "--port", "--tool-call-parser", "--reasoning-parser", "--engram-config",
        "--max-model-len", "--max-num-seqs", "--max-num-batched-tokens", "--kv-cache-memory-bytes",
        "--kv-cache-dtype", "--dtype", "--gpu-memory-utilization", "--seed", "--block-size",
        "--load-format", "--model-loader-extra-config", "--safetensors-load-strategy",
        "--safetensors-prefetch-num-threads",
        "--safetensors-prefetch-block-size", "--distributed-executor-backend",
        "--attention-backend", "--attention-config", "--tokenizer", "--tokenizer-mode",
    }
    options = {}
    args = iter(argv)
    for token in args:
        name, sep, value = token.partition("=")
        name = aliases.get(name, name.replace("_", "-"))
        _require(name not in options, f"duplicate {name}")
        if name in flags:
            _require(not sep, f"invalid {name} flag")
            options[name] = True
        else:
            _require(name in values, f"unverified serve option: {name}")
            if not sep:
                value = next(args, "")
            _require(value and (not value.startswith("-") or value == "-1"), f"missing value for {name}")
            options[name] = value
    load_format = options.get("--load-format", "auto")
    _require(re.fullmatch(r"[A-Za-z0-9_-]+", load_format) and load_format.lower() != "dummy",
             "unverified weight format")
    return options


def _launch(node, side, model, served, hca, capture, *, historical):
    # Read the actual invocation. Never execute saved commands or expand shell variables.
    cmd = node["command"]
    argv = shlex.split(cmd) if isinstance(cmd, str) else cmd
    i = argv.index("vllm")
    prefix = argv[:i]
    if prefix and prefix[-1] == "exec":
        prefix = prefix[:-1]
    _require(all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=[^;&|<>\s]+", arg) for arg in prefix),
             f"unexpected {side} launch prefix")
    _require(argv[i + 1] == "serve" and ((historical and argv[i + 2] == "$MODEL")
             or Path(argv[i + 2]).name == model), f"{side} checkpoint mismatch")
    options = _serve_options(argv[i + 3:])

    producer = side == "prefill"
    _require(options["--served-model-name"] == served and "--enable-expert-parallel" in options,
             f"{side} served model or EP mismatch")
    expected_a2a = "deepep_high_throughput" if producer else "deepep_low_latency"
    _require(options["--all2all-backend"] == expected_a2a
             and options["--moe-backend"] == "deep_gemm", f"wrong {side} EP or MoE backend")
    for axis, name in AXES.items():
        expected = "8" if axis == ("pcp" if producer else "dp") else "1"
        _require(options.get(f"--{name}-parallel-size", "1") == expected,
                 f"wrong {side} {axis} size")
    _require(("--enforce-eager" in options) == producer, "unexpected graph policy")
    _require(("--enable-layer-split" in options) == producer, "unexpected layer split policy")
    if not producer:
        _require("--cudagraph-metrics" in options, "missing decode graph metrics")
    spec = _json(options["--speculative-config"])
    _require(spec["method"] == "dspark" and _integer(spec["num_speculative_tokens"]) == WIDTH,
             f"wrong {side} speculative config")
    kv = _json(options["--kv-transfer-config"])
    extra = kv["kv_connector_extra_config"]
    _require(kv["kv_connector"] == "HcuLayerSplitMooncakeConnector"
             and kv["kv_connector_module_path"] == "hcu_vllm_das.mooncake_layer_split"
             and kv["kv_role"] == ("kv_producer" if producer else "kv_consumer")
             and extra["hcu_dspark_context"] is True and extra["device_name"] == hca,
             f"{side} connector mismatch")
    cc = options.get("--compilation-config")
    if producer or capture is None:
        _require(cc is None, "capture override in default arm")
    else:
        config = _json(cc)
        _require(set(config) == {"max_decode_cudagraph_capture_tokens"}
                 and _integer(config["max_decode_cudagraph_capture_tokens"], 1) == capture,
                 "capture override mismatch")


def _topology(pd, served, args):
    topology = pd["topology"]
    _require(topology["prefill"] == "PCP8 EP8 DSpark5 eager"
             and topology["decode"] == f"DP8 EP8 DSpark5 {args.expected_graph_mode}"
             and topology["connector"] == "HcuLayerSplitMooncakeConnector"
             and topology["transport"] == "Mooncake RDMA", "unexpected P/D topology")
    _require(isinstance(topology["hca"], list), "missing HCA list")
    for side, hca in zip(SIDES, topology["hca"], strict=True):
        _require(isinstance(hca, str) and hca.strip(), "missing HCA")
        _launch(pd[side], side, pd["model"], served, hca, args.capture_tokens,
                historical=args.historical)
    # P metrics are aggregated under one engine. Verify the eight actual owners separately.
    for name in ("source_owners", "swa_owners"):
        owners = pd["prefill"][name]
        _require(set(owners) == RANKS, f"missing {name} ranks")
        layers = []
        for row in owners.values():
            values = ast.literal_eval(row) if isinstance(row, str) else row
            _require(isinstance(values, list), f"invalid {name}")
            if name == "source_owners":
                _require(all(type(v) is int and v >= 0 for v in values), "invalid source layer")
            else:
                _require(values and all(isinstance(v, str) and v.strip() for v in values),
                         "missing SWA owner")
            layers.extend(values)
        _require(layers and len(set(layers)) == len(layers), f"missing or repeated {name}")


def _receipts(receipt, requests):
    """Reconcile optional decode evidence independently of the producer's counters."""
    _require(receipt["verdict"] == "PASS" and _integer(receipt["requests"]) == requests
             and _integer(receipt["unique_transfers"]) == requests
             and _integer(receipt["decode_engines"]) == len(RANKS), "wrong DSpark receipt count")
    for label, expected in (("requests_per_engine", requests),
                            ("draft_bytes_per_engine", _integer(receipt["draft_bytes"], 1))):
        values = receipt[label]
        _require(set(values) == RANKS and sum(_integer(values[k], 1) for k in RANKS) == expected,
                 f"DSpark {label} mismatch")
    groups = [str(_integer(i)) for i in receipt["draft_groups"]]
    pages = receipt["draft_pages"]
    _require(groups and len(set(groups)) == len(groups) and set(groups) == set(pages)
             and all(_integer(v, 1) >= requests for v in pages.values()), "invalid DSpark draft pages")
    _require(receipt["draft_bytes"] >= sum(pages.values())
             and all(receipt["draft_bytes_per_engine"][k] >= receipt["requests_per_engine"][k] * len(groups)
                     for k in RANKS), "DSpark draft bytes below page count")


def _transfers(window, model, requests, *, historical=False):
    engines = window["engines_checked"]
    _require(window["model_name"] == model and set(engines) == set(SIDES)
             and [_integer(engines[side]) for side in SIDES] == [1, 8],
             "unexpected Mooncake engine set or model")
    # Reuse the producer's invariants on the recorded deltas. Raw before/after
    # snapshots, including idle checks, remain the responsibility of vllm_evalscope.
    before = {side: dict.fromkeys(probe.TRANSFER_COUNTERS, 0) for side in SIDES}
    for side in SIDES:
        for name in probe.TRANSFER_COUNTERS:
            _integer(window[side][name])
    totals = probe.transfer_deltas(before, window)
    _require(totals["prefill"][probe.TRANSFERS] == requests * 8, "wrong producer transfer count")
    if "dspark_receipts" in window:
        _receipts(window["dspark_receipts"], requests)
    for key, side, counter in (("rdma", "decode", "port_rcv_data"),
                               ("rdma_tx", "prefill", "port_xmit_data")):
        if requests == 1 and key == "rdma_tx":
            continue
        port = window[key]
        _require(port["side"] == side, "RDMA side mismatch")
        if requests > 1:
            _require(port["counter"] == counter and port["scope"] == "port-wide", "wrong RDMA counter")
        probe.rdma_delta_bytes(0, _integer(port["counter_bytes"]), totals)
    zero = dict.fromkeys(probe.SPEC_COUNTERS, 0)
    for name in zero:
        _integer(window["speculative"][name])
    probe.speculative_deltas(zero, window["speculative"], WIDTH)
    if requests > 1:
        rows = window["decode_activity"]
        _require(set(rows) == RANKS, "incomplete decode activity")
        for rank, row in rows.items():
            _integer(row[probe.EXTERNAL], 1)
            probe.speculative_deltas(zero, row, WIDTH)
            # The scored PD window must demonstrate useful drafts on every
            # engine. A single probe can legitimately reject all proposals.
            if not historical:
                _require(row[probe.ACCEPTED] > 0, f"no accepted draft tokens on decode engine {rank}")
        for name in (probe.EXTERNAL, *probe.SPEC_COUNTERS):
            total = totals["decode"] if name == probe.EXTERNAL else window["speculative"]
            _require(sum(_integer(row[name]) for row in rows.values()) == total[name],
                     f"decode aggregate mismatch: {name}")


def _evaluation(ev):
    n = len(TASKS)
    _require(_integer(ev["passed"]) == _integer(ev["total"]) == n and all(
        ev[key] == [] for key in ("truncated", "empty_answers", "repeated_tail")), "HumanEval gate failed")
    _require(len(ev["results"]) == n and {r["task_id"] for r in ev["results"]} == set(TASKS),
             "missing or duplicate tasks")
    for row in ev["results"]:
        _require(row["passed"] is True and row["stop"] == "stop"
                 and _integer(row["output_tokens"], 1) > _integer(row["reasoning_tokens"], 1)
                 and _integer(row["reasoning_chars"], 1), "incomplete HumanEval response")
    window = ev["chat_window"]
    _require(window["verdict"] == "PASS" and all(_integer(window[key]) == n
             for key in ("expected", "requests", "successful_chat")), "wrong evaluation window")


def _graphs(graph, mode, capture):
    counts = dict.fromkeys(("FULL", "PIECEWISE", "NONE"), 0)
    for row in graph["batches"]:
        padded = _integer(row["padded"], 1)
        _require(padded >= _integer(row["tokens"], 1), "invalid graph padding")
        if capture is not None and row["mode"] == "FULL":
            _require(padded <= capture, "FULL graph exceeds capture limit")
        counts[row["mode"]] += _integer(row["count"], 1)
    _require(graph["captured"] is True and graph["verdict"] == "PASS" and graph["modes"] == [mode]
             and graph["dispatches"] == counts and counts["PIECEWISE"] > 0
             and all(type(v) is int for v in graph["dispatches"].values())
             and all(row["resolved"] == mode for row in graph.get("worker_adjustments", []))
             and (counts["FULL"] > 0) == (mode == "FULL_AND_PIECEWISE"), "graph evidence mismatch")
    return counts


def validate(args):
    pd = _json(args.pd.read_bytes())
    raw = args.evalscope.read_bytes()
    ev = _json(raw)
    _identity(pd, args, hashlib.sha256(raw).hexdigest())
    model = ev["model"]
    _require(isinstance(model, str) and model.strip(), "missing served model")
    _topology(pd, model, args)
    if not args.historical or "tools" in pd["probe"]:
        _check_tool_probes(pd["probe"].get("tools"))
    direct = pd["probe"]["probe"]
    _require(direct["direct_decode_reference"] is True and direct["model"] == model
             and re.fullmatch(r"[1-9][0-9]{4}", direct["answer"])
             and direct["answer"] == direct["reference"], "direct/proxy mismatch")
    rx = direct["deltas"]["rdma"]
    _require(rx["device"] == pd["topology"]["hca"][1] and _integer(rx["port"], 1),
             "probe RDMA endpoint mismatch")
    _transfers(direct["deltas"], model, 1)
    _evaluation(ev)
    _require(ev["mooncake"] == pd["mooncake"] and ev["graphs"] == pd["graphs"]["isolated_humaneval"],
             "PD and EvalScope windows differ")
    _transfers(ev["mooncake"], model, len(TASKS), historical=args.historical)
    counts = _graphs(ev["graphs"], args.expected_graph_mode, args.capture_tokens)
    return dict(verdict="HISTORICAL" if args.historical else "PASS",
                arm="default" if args.capture_tokens is None else "controlled",
                capture_tokens=args.capture_tokens, architecture=args.arch, model=model,
                runtime={k: pd["runtime"][k] for k in ("adapter", "plugin", "core")},
                adapter_tools=pd["adapter_tools"], dispatches=counts,
                passed=ev["passed"], transfers=pd["mooncake"]["prefill"][probe.TRANSFERS])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pd", type=Path)
    parser.add_argument("evalscope", type=Path)
    parser.add_argument("--arch", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--plugin", required=True)
    parser.add_argument("--core", required=True)
    parser.add_argument("--adapter-tools")
    parser.add_argument("--expected-graph-mode", choices=("FULL_AND_PIECEWISE", "PIECEWISE"),
                        default="FULL_AND_PIECEWISE")
    parser.add_argument("--capture-tokens", type=int)
    parser.add_argument("--historical", action="store_true", help="audit older evidence only (exit 2)")
    args = parser.parse_args(argv)
    try:
        report = validate(args)
    except (AttributeError, IndexError, KeyError, OSError, SyntaxError, TypeError, ValueError) as exc:
        report = {"verdict": "FAIL", "error": str(exc)}
    print(json.dumps(report))
    return {"PASS": 0, "FAIL": 1, "HISTORICAL": 2}[report["verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
