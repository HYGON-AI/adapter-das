# SPDX-License-Identifier: Apache-2.0
"""Package one measured Mooncake P/D run, then run the offline CI gate.

Use the two unmodified node objects and the JSON stdout of the direct-reference
and two tool probes. --arch and --adapter-tools identify the collection, not
substitutes for missing node runtime, launch or graph evidence.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shlex

from ci import vllm_pd_report as gate


def _launch(node, axis, mode):
    command = node["command"]
    argv = shlex.split(command) if isinstance(command, str) else command
    model = argv.index("vllm") + 2
    options = gate._serve_options(argv[model + 1:])
    kv = gate._json(options["--kv-transfer-config"])
    spec = gate._json(options["--speculative-config"])
    size = options[f"--{gate.AXES[axis]}-parallel-size"]
    ep = size if options.get("--enable-expert-parallel") else "1"
    method = "DSpark" if spec["method"] == "dspark" else spec["method"]
    policy = "eager" if options.get("--enforce-eager") else mode
    port = int(options["--port"])
    if not 1 <= port <= 65535:
        raise ValueError("invalid HTTP port")
    return dict(model=Path(argv[model]).name, port=port, connector=kv["kv_connector"],
                hca=kv["kv_connector_extra_config"]["device_name"],
                label=f"{axis.upper()}{size} EP{ep} {method}{spec['num_speculative_tokens']} {policy}")


def _package(args):
    raw = args.evalscope.read_bytes()
    ev = gate._json(raw)
    nodes = [gate._json(path.read_bytes()) for path in (args.prefill, args.decode)]
    for node in nodes:
        gate._check_node_labels(node, args.arch, args.adapter_tools)
    mode, = ev["graphs"]["modes"]
    launches = [_launch(nodes[0], "pcp", None), _launch(nodes[1], "dp", mode)]
    ports = [launch["port"] for launch in launches]
    hca = [launch["hca"] for launch in launches]
    if any(launch["model"] != args.model for launch in launches) or hca != args.hca:
        raise ValueError("checkpoint or HCA differs from launch")
    if args.ports is not None and args.ports != ports:
        raise ValueError("HTTP ports differ from launch")
    direct = gate._json(args.direct.read_bytes())
    tools = [gate._json(path.read_bytes()) for path in args.tools]
    if args.tools[0].samefile(args.tools[1]):
        raise ValueError("expected separate direct and proxy tool files")
    gate._check_tool_probes(tools)
    connector = launches[0]["connector"]
    rdma = "Mooncake" in connector and {"rdma", "rdma_tx"} <= ev["mooncake"].keys()
    topology = dict(prefill=launches[0]["label"], decode=launches[1]["label"],
                    connector=connector, transport="Mooncake RDMA" if rdma else None,
                    hca=hca, ports=ports)
    pd_path = args.out / f"{args.arch}-PD.json"
    ev_path = args.out / "EvalScope-humaneval.json"
    package = dict(humaneval_file=ev_path.name, humaneval_sha256=hashlib.sha256(raw).hexdigest(),
                   model=launches[0]["model"], architecture=args.arch, adapter_tools=args.adapter_tools,
                   runtime=nodes[0]["runtime"], topology=topology, prefill=nodes[0], decode=nodes[1],
                   probe=dict(probe=direct, tools=tools), graphs=dict(isolated_humaneval=ev["graphs"]),
                   mooncake=ev["mooncake"])
    encoded = json.dumps(package, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")
    args.out.mkdir(parents=True, exist_ok=False)
    with ev_path.open("xb") as dest:
        dest.write(raw)
    with pd_path.open("xb") as dest:
        dest.write(encoded)
    return pd_path, ev_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("prefill", "decode", "direct", "evalscope", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--tools", type=Path, nargs=2, required=True)
    parser.add_argument("--arch", choices=("gfx928", "gfx92a", "gfx936", "gfx938", "gfx946"), required=True)
    for key in ("model", "adapter", "adapter-tools", "plugin", "core"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--hca", nargs=2, required=True, metavar=("P_HCA", "D_HCA"))
    parser.add_argument("--ports", nargs=2, type=int, metavar=("P_PORT", "D_PORT"))
    parser.add_argument("--expected-graph-mode", choices=("FULL_AND_PIECEWISE", "PIECEWISE"), required=True)
    parser.add_argument("--capture-tokens", type=int)
    args = parser.parse_args(argv)
    try:
        pd, evaluation = _package(args)
    except (AttributeError, IndexError, KeyError, OSError, TypeError, ValueError) as exc:
        print(json.dumps({"verdict": "FAIL", "error": str(exc)}))
        return 1
    check = [str(pd), str(evaluation), "--arch", args.arch, "--adapter", args.adapter,
             "--adapter-tools", args.adapter_tools, "--plugin", args.plugin, "--core", args.core,
             "--expected-graph-mode", args.expected_graph_mode]
    if args.capture_tokens is not None:
        check.extend(["--capture-tokens", str(args.capture_tokens)])
    return gate.main(check)


if __name__ == "__main__":
    raise SystemExit(main())
