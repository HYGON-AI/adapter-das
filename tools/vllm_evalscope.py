# SPDX-License-Identifier: Apache-2.0
"""Validate a single EvalScope 1.16 HumanEval run without executing responses."""

import argparse
import json
import math
import re
from pathlib import Path

if __package__:
    from tools.vllm_output_diagnostics import repeated_tail
else:
    from vllm_output_diagnostics import repeated_tail

TASKS = tuple(f"HumanEval/{i}" for i in range(32))
_GENERATION = r"/v1/(?:chat/completions|completions|responses)"
_URL = rf'({_GENERATION})/?(?:\?[^"\s]*)?'
_UVICORN_POST = re.compile(rf'"POST {_URL} HTTP/[\d.]+"\s+([0-9]{{3}})\b')
_UVICORN_ACCESS = re.compile(
    r'(?:\(APIServer(?:_\d+)? pid=([1-9]\d*)\)\s+)?INFO:\s+\S+ - '
    rf'"POST {_URL} HTTP/\d+(?:\.\d+)?"\s+([0-9]{{3}})(?: [\w -]+)?'
)
_RUST_POST = re.compile(
    r'\(RustFrontend pid=([1-9][0-9]*)\)\s+\w+\s+[\d:., -]+'
    r'\[access_log\.rs:\d+\] HTTP response client=\S+ '
    rf'method=POST uri="{_URL}" version=HTTP/\d+(?:\.\d+)? '
    r'status=([0-9]{3}) latency=\S+'
)


def _chat_window(log_delta, expected, *, check_source=False):
    """Require one unambiguous source of HTTP responses, independent of graph rows."""
    posts, sources = [], set()
    malformed = False
    for line in re.sub(r"\x1b\[[0-9;]*m", "", log_delta).splitlines():
        if "POST" not in line or not re.search(_GENERATION + r'(?=[/?\s"]|$)', line):
            continue
        if "method=POST" in line or "[access_log.rs:" in line:
            match = _RUST_POST.fullmatch(line.strip())
            if match is None:
                malformed = True
                continue
            pid, path, status = match.groups()
            sources.add(("rust", pid))
            posts.append((path, status))
        elif '"POST ' in line:
            if check_source:
                match = _UVICORN_ACCESS.fullmatch(line.strip())
                if match is None:
                    malformed = True
                    continue
                pid, path, status = match.groups()
                sources.add(("uvicorn", pid))
                posts.append((path, status))
                continue
            records = _UVICORN_POST.findall(line)
            malformed |= len(records) != 1
            sources.add(("uvicorn", None))
            posts.extend(records)
    successful = posts.count(("/v1/chat/completions", "200"))
    passed = not malformed and len(sources) == 1 and len(posts) == successful == expected
    result = {"expected": expected, "requests": len(posts), "successful_chat": successful,
              "verdict": "PASS" if passed else "FAIL"}
    if check_source and len(sources) == 1:
        result["access_source"], result["access_pid"] = sources.pop()
    return result


def _check_frontend(frontend, before, delta, window, graphs):
    """Bind one 0.36 launch to its actual HTTP responses and graph producer."""
    from tools.vllm_model_suite import _core_graph_rows, runtime_evidence

    if not before.endswith("\n") or not delta.endswith("\n"):
        raise ValueError("incomplete log record at a snapshot boundary")
    before, delta = (re.sub(r"\x1b\[[0-9;]*m", "", log) for log in (before, delta))
    rust = frontend == "rust"
    runtime_evidence({"rust": rust}, before, {})
    markers = ("Frontend selection:", "Launching Rust frontend", "Started server process [")
    if (tuple(before.count(text) for text in markers) != (1, int(rust), int(not rust))
            or any(text in delta for text in markers)):
        raise ValueError("missing, repeated or mixed frontend startup")
    selection = re.search(
        r"^\(MainProcess pid=([1-9]\d*)\) (?:INFO|WARNING) [\d:., -]+"
        rf"\[frontend_selection\.py:\d+\] Frontend selection: frontend={frontend}\b",
        before, re.MULTILINE)
    if not selection:
        raise ValueError("missing Core frontend selection record")
    pid = selection[1]
    if window["access_source"] != ("rust" if rust else "uvicorn"):
        raise ValueError("wrong HTTP access source")
    if graphs.get("source") != ("worker_dispatch" if rust else None):
        raise ValueError("wrong graph source")
    if rust:
        launch = (rf"^\(MainProcess pid={pid}\) INFO [\d:., -]+"
                  r"\[(?:v1/)?utils\.py:\d+\] Launching Rust frontend: ")
        if not re.search(launch, before, re.MULTILINE):
            raise ValueError("Rust launch does not belong to the selected process")
        # Rust logs HTTP responses in the frontend and graph rows on output workers.
        frontend_pids = set(re.findall(r"^\(RustFrontend pid=(\d+)\)", before, re.MULTILINE))
        if frontend_pids != {window["access_pid"]}:
            raise ValueError("Rust frontend PID changed or missing at baseline")
        worker = r"^(\((?:Worker|EngineCore)\w* pid=\d+\)) "
        known = set(re.findall(worker, before, re.MULTILINE))
        # The worker extension writes a complete one-batch row atomically.
        # A truncated marker followed by an unrelated table is not a replay.
        record = (worker + r"INFO [\d:., -]+\[vllm_graph_worker\.py:\d+\] "
                  r"HCU worker dispatch dp=(\d+) rank=(\d+) - Mode: \S+ \*\*CUDAGraph Stats:\*\* "
                  r"\| \d+ \| \d+ \| \d+ \| (?:CUDAGraphMode\.)?(?:FULL|PIECEWISE|NONE) \| 1 \|\r?$")
        workers = re.findall(record, delta, re.MULTILINE)
        # One output rank per engine. Do not combine different workers' rows
        # just because both processes existed during startup.
        producers = {name for name, _, _ in workers}
        if (not workers or len(workers) != delta.count("**CUDAGraph Stats:**")
                or not producers <= known or len(producers) != len(set(workers))
                or len(producers) != len({dp for _, dp, _ in workers})):
            raise ValueError("unknown or ambiguous graph worker")
    else:
        # Stock Uvicorn access lines are PID-less. Require a unique Uvicorn
        # startup and Core stats from that same process. Check an explicit
        # access PID as well when the deployment prefixes those lines.
        if (not re.search(rf"^INFO:\s+Started server process \[{pid}\]\s*$", before, re.MULTILINE)
                or window["access_pid"] not in (None, pid)):
            raise ValueError("Uvicorn PID does not match frontend selection")
        logger = (rf"^\(APIServer(?:_\d+)? pid={pid}\) INFO [\d:., -]+"
                  r"\[cuda_graph\.py:\d+\] [ \t]*")
        tables = re.findall(logger + r"\*\*CUDAGraph Stats:\*\*", delta, re.MULTILINE)
        rows = re.findall(logger + r"(\|.*)$", delta, re.MULTILINE)
        if (not tables or len(tables) != delta.count("**CUDAGraph Stats:**")
                or [row.strip() for row in rows] != _core_graph_rows(delta)):
            raise ValueError("graph table does not belong to the Python API server")


def _one(root, pattern):
    files = list(root.glob(pattern))
    if len(files) != 1:
        raise ValueError(f"Expected one {pattern}, found {len(files)}")
    return files[0]


def _rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def _index(rows, field):
    found = {}
    for row in rows:
        task = field(row)
        if task in found or task not in TASKS:
            raise ValueError(f"Duplicate or unexpected task {task}")
        found[task] = row
    if len(found) != len(TASKS):
        raise ValueError("Incomplete HumanEval 0-31 run")
    return found


def _has_final_answer(choice):
    """A stop token and positive reasoning usage do not imply a final answer."""
    message = choice.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return bool(content.strip())
    return isinstance(content, list) and any(
        isinstance(part, dict) and part.get("type") == "text"
        and isinstance(part.get("text"), str) and part["text"].strip()
        for part in content
    )


def _reasoning_chars(choice):
    """Count structured, unredacted content separately from server token usage."""
    message = choice.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, list):
        return 0
    return sum(
        len(part["reasoning"])
        for part in content
        if isinstance(part, dict) and part.get("type") == "reasoning"
        and not part.get("redacted") and isinstance(part.get("reasoning"), str)
        and part["reasoning"].strip()
    )


def _repeated_tail(choice):
    """Report a short exact cycle in the last 2048 chars, without retaining text."""
    content = choice.get("message", {}).get("content")
    if isinstance(content, str):
        content = [{"text": content}]
    for part in reversed(content or []):
        if not isinstance(part, dict):
            continue
        if repeated_tail(part.get("text") or part.get("reasoning")):
            return True
    return False


def _generation(root, expected):
    # Never copy the whole task configuration. It may contain API credentials.
    import yaml

    path = _one(root, "configs/task_config.yaml")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))["generation_config"]
    keys = ("max_tokens", "temperature", "top_p", "top_k", "min_p", "seed",
            "repetition_penalty", "presence_penalty", "batch_size", "timeout", "retries")
    actual = {k: config[k] for k in keys if type(config.get(k)) in (int, float)}
    extra = config.get("extra_body") or {}
    # This is a request sampling parameter, not a chat-template option.
    budget = extra.get("thinking_token_budget")
    if budget is not None:
        if type(budget) is not int or budget < -1:
            raise ValueError("Invalid thinking_token_budget")
        actual["thinking_token_budget"] = budget
    template = extra.get("chat_template_kwargs") or {}
    if template.get("reasoning_effort") in ("low", "medium", "high", "xhigh"):
        actual["reasoning_effort"] = template["reasoning_effort"]
    if type(template.get("enable_thinking")) is bool:
        actual["enable_thinking"] = template["enable_thinking"]
    if not isinstance(expected, dict) or not expected:
        raise ValueError("Expected generation settings must be a nonempty JSON object")
    for key, value in expected.items():
        if key == "thinking_token_budget" and type(value) is not int:
            raise ValueError("Expected an integer thinking_token_budget")
        if (key not in actual or actual[key] != value
                or isinstance(actual[key], bool) != isinstance(value, bool)):
            raise ValueError(f"Unexpected or missing generation option: {key}")
    return actual


def inspect_run(root, model, *, require_thinking=False, require_reasoning_content=False,
                expected_generation=None):
    report = _one(root, "reports/*/humaneval.json")
    summary = json.loads(report.read_text(encoding="utf-8"))
    if (summary["dataset_name"] != "humaneval" or summary["num"] != 32
            or summary["model_name"] != report.parent.name):
        raise ValueError("Unexpected model or dataset summary")
    folder = report.parent.name
    basename = "humaneval_openai_humaneval.jsonl"
    preds = _index(_rows(root / "predictions" / folder / basename),
                   lambda row: row["metadata"]["task_id"])
    reviews = _index(_rows(root / "reviews" / folder / basename),
                     lambda row: row["sample_score"]["score"]["metadata"]["task_id"])
    if {p["index"] for p in preds.values()} != set(range(32)):
        raise ValueError("Unexpected or duplicated sample indices")
    items = []
    for task in TASKS:
        pred, review = preds[task], reviews[task]
        output = pred["model_output"]
        score = review["sample_score"]["score"]
        if (pred["index"] != review["index"] or pred["model"] != model
                or output.get("error") or len(output["choices"]) != 1
                or score["status"] != "success" or type(score["value"]["acc"]) is not bool):
            raise ValueError(f"Invalid inference or scoring evidence for {task}")
        usage = output["usage"]
        reasoning = usage.get("reasoning_tokens")
        if reasoning is None:
            reasoning = 0
        length = usage["output_tokens"]
        reason = output["choices"][0]["stop_reason"]
        if (type(length) is not int or length < 1 or type(reasoning) is not int
                or not 0 <= reasoning <= length or reason not in ("stop", "max_tokens")
                or (require_thinking and not reasoning)):
            raise ValueError(f"Invalid generation or missing reasoning evidence for {task}")
        items.append(dict(task_id=task, passed=score["value"]["acc"], stop=reason,
                          output_tokens=length, reasoning_tokens=reasoning))
        if require_reasoning_content:
            chars = _reasoning_chars(output["choices"][0])
            if not chars:
                raise ValueError(f"Missing structured reasoning content for {task}")
            items[-1]["reasoning_chars"] = chars
    passed = sum(x["passed"] for x in items)
    metrics = [m for m in summary["metrics"] if m["identity"] == {
        "name": "accuracy", "aggregation": "pass_at_k", "dimensions": {"k": 1},
    }]
    if (len(metrics) != 1 or metrics[0]["num"] != 32
            or not math.isclose(metrics[0]["score"], passed / 32, abs_tol=0.000051)):
        raise ValueError("EvalScope pass@1 disagrees with individual reviews")
    truncated = [x["task_id"] for x in items if x["stop"] == "max_tokens"]
    empty = [task for task in TASKS
             if not _has_final_answer(preds[task]["model_output"]["choices"][0])]
    repeated = [task for task in truncated
                if _repeated_tail(preds[task]["model_output"]["choices"][0])]
    result = dict(model=model, passed=passed, total=len(items), truncated=truncated,
                  empty_answers=empty, repeated_tail=repeated, results=items)
    if expected_generation is not None:
        result["generation"] = _generation(root, expected_generation)
        # The expected settings can be a subset. Enforce the recorded request
        # limit even when the caller only checks other generation settings.
        budget = result["generation"].get("thinking_token_budget", -1)
        if budget >= 0:
            for item in items:
                task = item["task_id"]
                if preds[task]["model_output"]["usage"].get("reasoning_tokens") is None:
                    raise ValueError(f"Missing reasoning usage for {task}")
                if item["reasoning_tokens"] > budget:
                    raise ValueError(f"Reported reasoning usage exceeds thinking_token_budget for {task}")
    return result


def _decode_activity(before, after, *, mooncake, speculative):
    """Report deltas only after identity, idle and reset checks on both snapshots."""
    from tools import vllm_mooncake_probe as probe

    counters = (probe.EXTERNAL,) if mooncake else ()
    if speculative:
        counters += probe.SPEC_COUNTERS
    required = tuple(name for name in (probe.EXTERNAL, probe.DRAFTS) if name in counters)
    activity = {}
    for key, start in before.engines.items():
        engine = key[1]
        changes = {name: after.engines[key][name] - start[name] for name in counters}
        for name in required:
            if changes[name] <= 0:
                raise ValueError(f"decode engine {engine} has no increase in {name}")
        activity[engine] = changes
    return activity


def inspect_speculative(paths, *, model, draft_width, expected_decode_engines=1,
                        require_active_decode_engines=False, require_all_draft_positions=False):
    """Count only drafts in a single service's isolated evaluation window."""
    from tools import vllm_mooncake_probe as probe

    if type(draft_width) is not int or draft_width < 1:
        raise ValueError("draft_width must be a positive integer")
    if type(expected_decode_engines) is not int or expected_decode_engines < 1:
        raise ValueError("expected_decode_engines must be a positive integer")
    width = draft_width if require_all_draft_positions else None
    before, after = (probe.metrics(path.read_text(encoding="utf-8"), position_width=width)
                     for path in paths)
    probe.check_engines(before, after, expected_engines=expected_decode_engines,
                        require_idle=True, expected_model=model)
    delta = probe.speculative_deltas(before, after, draft_width)
    if require_all_draft_positions:
        delta.update(probe.draft_position_deltas(before, after, draft_width))
    if require_active_decode_engines:
        delta["decode_activity"] = _decode_activity(before, after, mooncake=False, speculative=True)
    return {**delta, "engines_checked": len(before.engines), "draft_width": draft_width}


def inspect_mooncake(paths, *, draft_width=None, transfers_per_task=1,
                     expected_decode_engines=None, expected_model=None, rdma_rx_counters=None,
                     rdma_tx_counters=None,
                     require_active_decode_engines=False):
    """Check the isolated transfer total after validating each visible engine.

    Core aggregates worker statistics before exporting them. Engine counts do
    not determine the expected number of producer transfers per task.
    """
    from tools import vllm_mooncake_probe as probe

    if type(transfers_per_task) is not int or transfers_per_task < 1:
        raise ValueError("transfers_per_task must be a positive integer")
    if expected_decode_engines is not None and (
        type(expected_decode_engines) is not int or expected_decode_engines < 1
    ):
        raise ValueError("expected_decode_engines must be a positive integer")
    if rdma_tx_counters is not None:
        if rdma_rx_counters is None:
            raise ValueError("RDMA TX counters require RX counters")
        snapshots = [Path(path).stat() for path in (*rdma_rx_counters, *rdma_tx_counters)]
        if len({(st.st_dev, st.st_ino) for st in snapshots}) != 4:
            raise ValueError("provide four distinct TX and RX snapshots")
    if rdma_rx_counters is not None and expected_decode_engines is None:
        raise ValueError("RDMA RX counters require expected_decode_engines")
    if require_active_decode_engines and expected_decode_engines is None:
        raise ValueError("decode activity requires expected_decode_engines")
    p0, p1, d0, d1 = (probe.metrics(path.read_text(encoding="utf-8")) for path in paths)
    delta = probe.transfer_deltas(
        dict(prefill=p0, decode=d0), dict(prefill=p1, decode=d1),
        expected_decode_engines=expected_decode_engines,
        require_idle=expected_decode_engines is not None, expected_model=expected_model,
    )
    expected = len(TASKS) * transfers_per_task
    observed = delta["prefill"][probe.TRANSFERS]
    if observed != expected:
        raise ValueError(f"Expected {expected} producer transfers "
                         f"({len(TASKS)} tasks × {transfers_per_task}), observed {observed}")
    if delta["prefill"][probe.BYTES] <= 0:
        raise ValueError("Expected positive producer transfer bytes")
    if draft_width is not None:
        delta["speculative"] = probe.speculative_deltas(d0, d1, draft_width)
    if require_active_decode_engines:
        delta["decode_activity"] = _decode_activity(
            d0, d1, mooncake=True, speculative=draft_width is not None,
        )
    # Keep the original RX key for older single-ended reports. HCA port
    # counters include other traffic, so check each side against payload
    # bytes independently without requiring identical port-level totals.
    for key, side, counter, pair in (
        ("rdma", "decode", "port_rcv_data", rdma_rx_counters),
        ("rdma_tx", "prefill", "port_xmit_data", rdma_tx_counters),
    ):
        if pair is not None:
            start, end = map(probe.read_rdma_bytes, pair)
            delta[key] = dict(side=side, counter=counter, scope="port-wide",
                              counter_bytes=probe.rdma_delta_bytes(start, end, delta))
    return delta


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--require-thinking", action="store_true",
                        help="require positive server-reported reasoning token counts")
    parser.add_argument("--require-reasoning-content", action="store_true",
                        help="require structured nonempty reasoning content on every task")
    parser.add_argument("--minimum-passed", type=int, choices=range(33))
    parser.add_argument("--expected-generation", type=json.loads,
                        help="JSON subset to check against EvalScope task_config.yaml")
    metrics = parser.add_mutually_exclusive_group()
    metrics.add_argument("--mooncake-metrics", nargs=4, type=Path,
                         metavar=("P_BEFORE", "P_AFTER", "D_BEFORE", "D_AFTER"),
                         help="Check prefill and decode counters per exposed engine, "
                              "or totals for legacy unlabeled snapshots")
    metrics.add_argument("--speculative-metrics", nargs=2, type=Path, metavar=("BEFORE", "AFTER"),
                         help="Check idle snapshots of one service with --draft-width. "
                              "Require one labeled engine unless --expected-decode-engines is set.")
    parser.add_argument("--transfers-per-task", type=int,
                        help="Expected successful producer transfers per task (default 1)")
    parser.add_argument("--expected-decode-engines", type=int,
                        help="Require idle, labeled snapshots for --model with exactly this "
                             "many decode engines (e.g. 8 for DP8)")
    parser.add_argument("--require-active-decode-engines", action="store_true",
                        help="Require each expected engine to consume external KV for Mooncake "
                             "and produce drafts when checking speculative decoding")
    parser.add_argument("--rdma-tx-counters", nargs=2, type=Path, metavar=("BEFORE", "AFTER"),
                        help="Pair raw prefill port_xmit_data snapshots with --rdma-rx-counters.")
    parser.add_argument("--rdma-rx-counters", nargs=2, type=Path, metavar=("BEFORE", "AFTER"),
                        help="Raw port_rcv_data snapshots from the same decode HCA port. "
                             "Port-wide traffic includes unrelated requests.")
    parser.add_argument("--draft-width", type=int,
                        help="Verify the observed decode draft width from metrics")
    parser.add_argument("--require-all-draft-positions", action="store_true",
                        help="Check per-engine fixed-width verified and accepted counts and "
                             "require every draft position to have acceptance in the window")
    parser.add_argument("--graph-logs", nargs=2, type=Path, metavar=("BEFORE", "AFTER"),
                        help="Snapshots of one server log around the isolated requests")
    parser.add_argument("--verify-chat-window", action="store_true",
                        help="Require one logged HTTP 200 chat request per task and "
                             "no extra generation requests in the graph window")
    parser.add_argument("--verify-dspark-receipts", action="store_true",
                        help="Verify one DSpark receive per scored request on the decode workers "
                             "in addition to the independent producer transfer count")
    parser.add_argument("--expected-frontend", choices=("python", "rust"),
                        help="Bind --verify-chat-window to the selected frontend, "
                             "its startup records and the expected graph source")
    parser.add_argument("--expected-graph-mode",
                        choices=("FULL_AND_PIECEWISE", "PIECEWISE", "FULL"))
    args = parser.parse_args(argv)
    if bool(args.graph_logs) != bool(args.expected_graph_mode):
        parser.error("--graph-logs and --expected-graph-mode must be supplied together")
    if args.verify_chat_window and not args.graph_logs:
        parser.error("--verify-chat-window requires --graph-logs")
    if args.expected_frontend and not args.verify_chat_window:
        parser.error("--expected-frontend requires --verify-chat-window")
    if args.verify_dspark_receipts and not (args.verify_chat_window and args.mooncake_metrics
                                          and args.draft_width and args.expected_decode_engines):
        parser.error("--verify-dspark-receipts requires --verify-chat-window, --mooncake-metrics, "
                     "--draft-width and --expected-decode-engines")
    has_metrics = args.mooncake_metrics or args.speculative_metrics
    if args.speculative_metrics and args.draft_width is None:
        parser.error("--speculative-metrics requires --draft-width")
    if args.require_all_draft_positions and not args.speculative_metrics:
        parser.error("--require-all-draft-positions requires --speculative-metrics")
    if args.draft_width is not None and (not has_metrics or args.draft_width < 1):
        parser.error("--draft-width requires positive width and --mooncake-metrics or --speculative-metrics")
    if args.transfers_per_task is not None and (
        not args.mooncake_metrics or args.transfers_per_task < 1
    ):
        parser.error("--transfers-per-task requires a positive integer and --mooncake-metrics")
    if args.expected_decode_engines is not None and (
        not has_metrics or args.expected_decode_engines < 1
    ):
        parser.error("--expected-decode-engines requires a positive integer and a metrics window")
    if args.rdma_tx_counters and not args.rdma_rx_counters:
        parser.error("--rdma-tx-counters requires --rdma-rx-counters")
    if args.rdma_rx_counters and (not args.mooncake_metrics or args.expected_decode_engines is None):
        parser.error("--rdma-rx-counters requires --mooncake-metrics and --expected-decode-engines")
    if args.require_active_decode_engines and args.expected_decode_engines is None:
        parser.error("--require-active-decode-engines requires --expected-decode-engines")
    return args


def validate(args):
    """Read a single window. Keep the report available even when a gate fails."""
    result = inspect_run(args.run, args.model, require_thinking=args.require_thinking,
                         require_reasoning_content=args.require_reasoning_content,
                         expected_generation=args.expected_generation)
    if args.mooncake_metrics:
        result["mooncake"] = inspect_mooncake(
            args.mooncake_metrics, draft_width=args.draft_width,
            transfers_per_task=1 if args.transfers_per_task is None else args.transfers_per_task,
            expected_decode_engines=args.expected_decode_engines,
            expected_model=args.model if args.expected_decode_engines is not None else None,
            rdma_rx_counters=args.rdma_rx_counters, rdma_tx_counters=args.rdma_tx_counters,
            require_active_decode_engines=args.require_active_decode_engines,
        )
    elif args.speculative_metrics:
        result["speculative"] = inspect_speculative(
            args.speculative_metrics, model=args.model, draft_width=args.draft_width,
            expected_decode_engines=args.expected_decode_engines or 1,
            require_active_decode_engines=args.require_active_decode_engines,
            require_all_draft_positions=args.require_all_draft_positions,
        )
    if args.graph_logs:
        from tools.vllm_model_suite import graph_evidence

        before, after = (path.read_text(encoding="utf-8", errors="replace")
                         for path in args.graph_logs)
        result["graphs"] = graph_evidence(after, previous_log=before,
                                          expected_mode=args.expected_graph_mode)
        if args.verify_chat_window:
            delta = after[len(before):]
            window = _chat_window(delta, result["total"], check_source=bool(args.expected_frontend))
            if args.expected_frontend and window["verdict"] == "PASS":
                try:
                    _check_frontend(args.expected_frontend, before, delta, window, result["graphs"])
                except ValueError as exc:
                    window.update(verdict="FAIL", error=str(exc))
                else:
                    window["frontend"] = args.expected_frontend
            result["chat_window"] = window
            if window["verdict"] != "PASS":
                result["unverified_graphs"] = result.pop("graphs")
            elif args.verify_dspark_receipts:
                from tools.vllm_mooncake_probe import dspark_receipt_window

                result["mooncake"]["dspark_receipts"] = dspark_receipt_window(
                    before, after, expected_requests=result["total"],
                    expected_decode_engines=args.expected_decode_engines,
                )
    return result


def passed(args, result):
    if "unverified_graphs" in result:
        raise ValueError(f"Unverified chat window: {result['chat_window']}")
    if args.graph_logs and result["graphs"]["verdict"] != "PASS":
        graphs = result["graphs"]
        details = ", ".join(graphs.get("coverage_issues", []))
        raise ValueError(f"Unexpected graph dispatches: {graphs['dispatches']} {details}".rstrip())
    return (not result["truncated"] and not result["empty_answers"]
            and (args.minimum_passed is None or result["passed"] >= args.minimum_passed))


def main():
    args = parse_args()
    result = validate(args)
    print(json.dumps(result, indent=2))
    if not passed(args, result):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
