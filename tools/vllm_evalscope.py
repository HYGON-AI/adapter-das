# SPDX-License-Identifier: Apache-2.0
"""Validate a single EvalScope 1.16 HumanEval run without executing responses."""

import argparse
import json
import math
import re
from pathlib import Path

if __package__:
    from tools.vllm_humaneval_tasks import DEFAULT_TASK_COUNT, TASK_COUNTS, task_ids
    from tools.vllm_metric_window import RUST_ACCESS_PREFIX, RUST_HTTP_TRACE
    from tools.vllm_output_diagnostics import repeated_tail
    from tools.vllm_parallel_profile import (
        PROFILES, TP_EP_AXES, check_layout, check_tp_ep_layout, resolve_graph_mode, worker_dispatches,
    )
else:
    from vllm_humaneval_tasks import DEFAULT_TASK_COUNT, TASK_COUNTS, task_ids
    from vllm_metric_window import RUST_ACCESS_PREFIX, RUST_HTTP_TRACE
    from vllm_output_diagnostics import repeated_tail
    from vllm_parallel_profile import (
        PROFILES, TP_EP_AXES, check_layout, check_tp_ep_layout, resolve_graph_mode, worker_dispatches,
    )

TASKS = task_ids(DEFAULT_TASK_COUNT)
_GENERATION = r"/v1/(?:chat/completions|completions|responses)"
_URL = rf'({_GENERATION})/?(?:\?[^"\s]*)?'
_UVICORN_POST = re.compile(rf'"POST {_URL} HTTP/[\d.]+"\s+([0-9]{{3}})\b')
_UVICORN_ACCESS = re.compile(
    r'(?:\(APIServer(?:_\d+)? pid=([1-9]\d*)\)\s+)?INFO:\s+\S+ - '
    rf'"POST {_URL} HTTP/\d+(?:\.\d+)?"\s+([0-9]{{3}})(?: [\w -]+)?'
)
_RUST_POST = re.compile(
    RUST_ACCESS_PREFIX + rf'method=POST uri="{_URL}" version=HTTP/\d+(?:\.\d+)? '
    r'status=([0-9]{3}) latency=\S+'
)
# A cold Rust frontend may initialize its request pool inside the first POST
# span. Bind this notice to the same PID without counting it as a response.
_RUST_POOL_NOTICE = re.compile(
    r'\(RustFrontend pid=([1-9]\d*)\)\s+INFO\s+[\d:., -]+'
    r'\[(?:src/server/src/)?runtime\.rs:\d+\] '
    rf'request\{{method=POST uri={_GENERATION} version=HTTP/\d+(?:\.\d+)?\}}: '
    r'capping request runtime worker threads, set VLLM_RS_REQUEST_WORKER_THREADS '
    r'to override available_parallelism=\d+ capped_worker_threads=\d+'
)


def _chat_window(log_delta, expected, *, check_source=False):
    """Require one unambiguous source of HTTP responses, independent of graph rows."""
    posts, sources = [], set()
    malformed = False
    for line in re.sub(r"\x1b\[[0-9;]*m", "", log_delta).splitlines():
        if "POST" not in line or not re.search(_GENERATION + r'(?=[/?\s"]|$)', line):
            continue
        if RUST_HTTP_TRACE.fullmatch(line.strip()):
            continue
        if notice := _RUST_POOL_NOTICE.fullmatch(line.strip()):
            sources.add(("rust", notice.group(1)))
            continue
        if "method=POST" in line or "access_log.rs:" in line:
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
    if len(sources) == 1:
        source, pid = sources.pop()
        # Rust access records always identify the frontend, even without
        # metrics or a CLI hint. Legacy Uvicorn records can omit the PID.
        if check_source or source == "rust":
            result["access_source"], result["access_pid"] = source, pid
    return result


def _check_access(frontend, before, delta, window, *, bootstrap_pid=None):
    """Match one API process to the HTTP responses in its measured interval."""
    from tools.vllm_model_suite import runtime_evidence

    if not before.endswith("\n") or not delta.endswith("\n"):
        raise ValueError("incomplete log record at a snapshot boundary")
    before, delta = (re.sub(r"\x1b\[[0-9;]*m", "", log) for log in (before, delta))
    rust = frontend == "rust"
    runtime_evidence({"rust": rust}, before, {})
    if bootstrap_pid is not None:
        # Only the verified producer rank zero may host a second Uvicorn server.
        # Keep the ordinary one-server check for the API and every other mode.
        bootstrap = rf"^INFO:\s+Started server process \[{bootstrap_pid}\]\s*$"
        before, count = re.subn(bootstrap, "", before, flags=re.MULTILINE)
        if count != 1:
            raise ValueError("missing or ambiguous Mooncake bootstrap process")
    markers = ("Frontend selection:", "Launching Rust frontend", "Started server process [")
    if (tuple(before.count(text) for text in markers) != (1, int(rust), int(not rust))
            or any(text in delta for text in markers)):
        raise ValueError("missing, repeated or mixed frontend startup")
    selection = re.search(
        r"^\(MainProcess pid=([1-9]\d*)\) (?:INFO|WARNING) [\d:., -]+"
        rf"\[(?:entrypoints/launchers/)?frontend_selection\.py:\d+\] Frontend selection: frontend={frontend}\b",
        before, re.MULTILINE)
    if not selection:
        raise ValueError("missing Core frontend selection record")
    pid = selection[1]
    if window["access_source"] != ("rust" if rust else "uvicorn"):
        raise ValueError("wrong HTTP access source")
    if rust:
        launch = (rf"^\(MainProcess pid={pid}\) INFO [\d:., -]+"
                  r"\[(?:v1/)?utils\.py:\d+\] Launching Rust frontend: ")
        if not re.search(launch, before, re.MULTILINE):
            raise ValueError("Rust launch does not belong to the selected process")
        # Rust logs HTTP responses in the frontend and graph rows on output workers.
        frontend_pids = set(re.findall(r"^\(RustFrontend pid=(\d+)\)", before, re.MULTILINE))
        if frontend_pids != {window["access_pid"]}:
            raise ValueError("Rust frontend PID changed or missing at baseline")
    elif (not re.search(rf"^INFO:\s+Started server process \[{pid}\]\s*$", before, re.MULTILINE)
          or window["access_pid"] not in (None, pid)):
        # Stock Uvicorn access records omit the PID. Its sole API startup
        # must still belong to the process that selected the frontend.
        raise ValueError("Uvicorn PID does not match frontend selection")
    return pid, before, delta


def _check_graph_source(frontend, delta, graphs):
    rust = frontend == "rust"
    if graphs.get("source") != ("worker_dispatch" if rust else None):
        if rust and "**CUDAGraph Stats:**" not in delta:
            raise ValueError(
                "missing Rust worker dispatch statistics in this window. Start the server with "
                "--cudagraph-metrics --worker-extension-cls tools.vllm_graph_worker.GraphDispatchWorker")
        raise ValueError(f"wrong graph source for {frontend} frontend")


def _check_frontend(frontend, before, delta, window, graphs, *, bootstrap_pid=None,
                    decode_window=None, require_active_decode_engines=False):
    """Bind one 0.36 launch to its actual HTTP responses and graph producer."""
    from tools.vllm_model_suite import _core_graph_rows

    pid, before, delta = _check_access(frontend, before, delta, window, bootstrap_pid=bootstrap_pid)
    _check_graph_source(frontend, delta, graphs)
    if frontend == "rust":
        dispatch = worker_dispatches(before, delta)
        if decode_window is not None:
            # Match actual DP labels, not the engine count. Idle engines may
            # leave gaps and active engines can contribute different modes.
            active = {dp for dp, count in decode_window["requests_per_engine"].items() if count > 0}
            if not dispatch <= active or (require_active_decode_engines and dispatch != active):
                raise ValueError(f"graph workers {sorted(dispatch)} disagree with "
                                 f"active decode engines {sorted(active)}")
    else:
        logger = (rf"^\(APIServer(?:_\d+)? pid={pid}\) INFO [\d:., -]+"
                  r"\[(?:compilation/)?cuda_graph\.py:\d+\] [ \t]*")
        tables = re.findall(logger + r"\*\*CUDAGraph Stats:\*\*", delta, re.MULTILINE)
        rows = re.findall(logger + r"(\|.*)$", delta, re.MULTILINE)
        if (not tables or len(tables) != delta.count("**CUDAGraph Stats:**")
                or [row.strip() for row in rows] != _core_graph_rows(delta)):
            raise ValueError("graph table does not belong to the Python API server")


def _prefill_chat_window(before, after, expected):
    """The proxy forwards the same chat route to P, independently of D's frontend."""
    delta = after[len(before):]
    if "Initializing Mooncake Transfer Engine worker " in delta:
        raise ValueError("Mooncake prefill worker changed during scoring")
    window = _chat_window(delta, expected, check_source=True)
    if window["verdict"] != "PASS":
        raise ValueError("invalid prefill chat window")
    frontend = "rust" if window["access_source"] == "rust" else "python"
    bootstrap_pid = None
    # External bootstrap has no local Uvicorn process. If an extra startup
    # exists, it must be the Mooncake worker with rank zero on every axis.
    if before.count("Started server process [") > int(frontend == "python"):
        owners = re.findall(
            r"^\((?:Worker|EngineCore)(?:_(?:DP|PP|PCP|TP|DCP|EP)0)* pid=([1-9]\d*)\) [^\n]*"
            r"\[mooncake_connector\.py:\d+\] Initializing Mooncake Transfer Engine worker ",
            re.sub(r"\x1b\[[0-9;]*m", "", before), re.MULTILINE)
        if len(owners) != 1:
            raise ValueError("missing or ambiguous prefill bootstrap owner")
        bootstrap_pid = owners[0]
    _check_access(frontend, before, delta, window, bootstrap_pid=bootstrap_pid)
    window["frontend"] = frontend
    return window


def _one(root, pattern):
    files = list(root.glob(pattern))
    if len(files) != 1:
        raise ValueError(f"Expected one {pattern}, found {len(files)}")
    return files[0]


def _rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def _index(rows, field, tasks):
    found = {}
    for row in rows:
        task = field(row)
        if task in found or task not in tasks:
            raise ValueError(f"Duplicate or unexpected task {task}")
        found[task] = row
    if len(found) != len(tasks):
        raise ValueError(f"Incomplete HumanEval 0-{len(tasks) - 1} run")
    return found


def _answer_text(choice):
    """Match EvalScope 1.16 ChatMessage.text, excluding reasoning parts."""
    message = choice.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "\n".join(part["text"] for part in content if isinstance(part, dict)
                     and part.get("type") == "text" and isinstance(part.get("text"), str))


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
    """Report an exact cycle in the last 2048 chars, without retaining text."""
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
    # EvalScope can pass the OpenAI option directly or via extra_body.
    # Do not let template defaults mask a different request-level setting.
    efforts = [source["reasoning_effort"] for source in (config, extra, template)
               if source.get("reasoning_effort") is not None]
    if any(value != efforts[0] for value in efforts[1:]):
        raise ValueError("Conflicting reasoning_effort settings")
    if efforts and efforts[0] in ("low", "medium", "high", "xhigh", "max"):
        actual["reasoning_effort"] = efforts[0]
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


def _execution_status(sample, task, answer):
    """EvalScope's successful scoring status also covers wrong and timed-out answers."""
    score = sample["score"]
    source = sample.get("sample_metadata")
    execution = score["metadata"].get("execution_result")
    if (score.get("prediction") != answer
            or not isinstance(source, dict) or source.get("task_id") != task
            or not isinstance(execution, dict) or execution.get("task_id") != task
            or execution.get("passed") is not score["value"]["acc"]):
        raise ValueError(f"Inconsistent HumanEval execution evidence for {task}")
    detail = execution.get("result")
    if execution["passed"]:
        if detail == "passed":
            return "passed"
    elif detail == "timed out":
        return "timeout"
    elif isinstance(detail, str) and detail.startswith("failed: "):
        # The suffix may include arbitrary output from submitted code.
        return "failed"
    raise ValueError(f"Invalid HumanEval execution result for {task}")


def inspect_run(root, model, *, require_thinking=False, require_reasoning_content=False,
                expected_generation=None, task_count=DEFAULT_TASK_COUNT):
    tasks = task_ids(task_count)
    report = _one(root, "reports/*/humaneval.json")
    summary = json.loads(report.read_text(encoding="utf-8"))
    if (summary["dataset_name"] != "humaneval" or type(summary["num"]) is not int
            or summary["num"] != task_count
            or summary["model_name"] != report.parent.name):
        raise ValueError("Unexpected model or dataset summary")
    folder = report.parent.name
    basename = "humaneval_openai_humaneval.jsonl"
    preds = _index(_rows(root / "predictions" / folder / basename),
                   lambda row: row["metadata"]["task_id"], tasks)
    reviews = _index(_rows(root / "reviews" / folder / basename),
                     lambda row: row["sample_score"]["score"]["metadata"]["task_id"], tasks)
    if (any(type(p["index"]) is not int for p in preds.values())
            or {p["index"] for p in preds.values()} != set(range(task_count))):
        raise ValueError("Unexpected or duplicated sample indices")
    items = []
    empty = []
    for task in tasks:
        pred, review = preds[task], reviews[task]
        output = pred["model_output"]
        score = review["sample_score"]["score"]
        if (type(review["index"]) is not int or pred["index"] != review["index"] or pred["model"] != model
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
        answer = _answer_text(output["choices"][0])
        if not answer.strip():
            empty.append(task)
        items.append(dict(task_id=task, passed=score["value"]["acc"], stop=reason,
                          execution=_execution_status(review["sample_score"], task, answer),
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
    if (len(metrics) != 1 or type(metrics[0]["num"]) is not int or metrics[0]["num"] != task_count
            or type(metrics[0]["score"]) not in (float, int)
            or not math.isclose(metrics[0]["score"], passed / task_count, abs_tol=0.000051)):
        raise ValueError("EvalScope pass@1 disagrees with individual reviews")
    truncated = [x["task_id"] for x in items if x["stop"] == "max_tokens"]
    repeated = [task for task in truncated
                if _repeated_tail(preds[task]["model_output"]["choices"][0])]
    # A scorer may execute a complete code block before the response is cut off.
    # Keep pass@1 intact even if that response also lacks final text.
    incomplete = set(truncated).union(empty)
    incomplete_passes = [x["task_id"] for x in items if x["passed"] and x["task_id"] in incomplete]
    result = dict(model=model, passed=passed, total=len(items), truncated=truncated,
                  complete_passed=passed - len(incomplete_passes),
                  incomplete_passes=incomplete_passes, empty_answers=empty,
                  repeated_tail=repeated, results=items)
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


def _metric_text(snapshot):
    return snapshot.decode("utf-8") if isinstance(snapshot, bytes) else snapshot.read_text(encoding="utf-8")


def inspect_speculative(paths, *, model, draft_width, expected_decode_engines=1,
                        require_active_decode_engines=False, require_all_draft_positions=False,
                        output_lengths=None):
    """Count only drafts in a single service's isolated evaluation window."""
    from tools import vllm_mooncake_probe as probe

    if type(draft_width) is not int or draft_width < 1:
        raise ValueError("draft_width must be a positive integer")
    if type(expected_decode_engines) is not int or expected_decode_engines < 1:
        raise ValueError("expected_decode_engines must be a positive integer")
    width = draft_width if require_all_draft_positions else None
    before, after = (probe.metrics(_metric_text(path),
                                   position_width=width, request_window=output_lengths is not None)
                     for path in paths)
    probe.check_engines(before, after, expected_engines=expected_decode_engines,
                        require_idle=True, expected_model=model)
    delta = probe.speculative_deltas(before, after, draft_width)
    if output_lengths is not None:
        delta["request_window"] = probe.request_window(
            before, after, side="decode", requests=len(output_lengths), output_lengths=output_lengths,
            require_active=require_active_decode_engines,
        )
    if require_all_draft_positions:
        delta.update(probe.draft_position_deltas(before, after, draft_width))
    if require_active_decode_engines:
        delta["decode_activity"] = _decode_activity(before, after, mooncake=False, speculative=True)
    return {**delta, "engines_checked": len(before.engines), "draft_width": draft_width}


def inspect_mooncake(paths, *, draft_width=None, transfers_per_task=1,
                     expected_decode_engines=None, expected_model=None, rdma_rx_counters=None,
                     rdma_tx_counters=None,
                     require_active_decode_engines=False, require_all_draft_positions=False,
                     output_lengths=None, task_count=DEFAULT_TASK_COUNT):
    """Check the isolated transfer total after validating each visible engine.

    Core aggregates worker statistics before exporting them. Engine counts do
    not determine the expected number of producer transfers per task.
    """
    from tools import vllm_mooncake_probe as probe

    task_ids(task_count)
    if output_lengths is not None and len(output_lengths) != task_count:
        raise ValueError("Output count does not match the expected HumanEval task count")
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
    if require_all_draft_positions and (not draft_width or not expected_decode_engines):
        raise ValueError("Mooncake position checks require a draft width and a decode engine count")
    width = draft_width if require_all_draft_positions else None
    verify_window = output_lengths is not None
    p0, p1, d0, d1 = (probe.metrics(_metric_text(path), request_window=verify_window,
                                    position_width=width if i >= 2 else None)
                      for i, path in enumerate(paths))
    # Legacy aggregate scrapes can still be inspected, but cannot attest to
    # a particular service and must never turn a scored evaluation green.
    legacy = verify_window and not d0.engines and expected_decode_engines is None
    delta = probe.transfer_deltas(
        dict(prefill=p0, decode=d0), dict(prefill=p1, decode=d1),
        expected_decode_engines=expected_decode_engines,
        require_idle=expected_decode_engines is not None or (verify_window and not legacy),
        expected_model=None if legacy else expected_model,
    )
    expected = task_count * transfers_per_task
    observed = delta["prefill"][probe.TRANSFERS]
    if observed != expected:
        raise ValueError(f"Expected {expected} producer transfers "
                         f"({task_count} tasks × {transfers_per_task}), observed {observed}")
    if delta["prefill"][probe.BYTES] <= 0:
        raise ValueError("Expected positive producer transfer bytes")
    if verify_window and not legacy:
        delta["request_window"] = dict(
            prefill=probe.request_window(p0, p1, side="prefill", requests=task_count),
            decode=probe.request_window(d0, d1, side="decode", requests=task_count,
                                        output_lengths=output_lengths,
                                        require_active=require_active_decode_engines),
        )
    if draft_width is not None:
        delta["speculative"] = probe.speculative_deltas(d0, d1, draft_width)
        if require_all_draft_positions:
            delta["speculative"].update(probe.draft_position_deltas(d0, d1, draft_width))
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
    parser.add_argument("--task-count", type=int, choices=TASK_COUNTS, default=DEFAULT_TASK_COUNT,
                        help="Check exactly the first N HumanEval tasks (default 32)")
    parser.add_argument("--minimum-passed", type=int)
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
    parser.add_argument("--prefill-logs", nargs=2, type=Path, metavar=("P_BEFORE", "P_AFTER"),
                        help="Bind the producer metrics to the same round as the decode --graph-logs. "
                             "For layerwise MTP use --layerwise-mtp instead.")
    parser.add_argument("--verify-chat-window", action="store_true",
                        help="Require one logged HTTP 200 chat request per task and "
                             "no extra generation requests in the graph window")
    parser.add_argument("--verify-dspark-receipts", action="store_true",
                        help="Match DSpark transfers across prefill and decode scheduler windows "
                             "and decode worker receipts, independently of producer transfer counts")
    parser.add_argument("--expected-frontend", choices=("python", "rust"),
                        help="Bind --verify-chat-window to the selected frontend, "
                             "its startup records and the expected graph source")
    parser.add_argument("--expected-graph-mode",
                        choices=("FULL_AND_PIECEWISE", "PIECEWISE", "FULL", "FULL_DECODE_ONLY"))
    parser.add_argument("--mtp-layout", choices=(*PROFILES, *TP_EP_AXES),
                        help="Verify the single-node Python MTP layout and derive graph "
                             "coverage from the same service's Core startup records")
    parser.add_argument("--parallel-size", type=int, help="Expected size of the MTP layout axis")
    parser.add_argument("--tensor-parallel-size", type=int,
                        help="Required TP size for --mtp-layout pp or dcp, both with EP")
    parser.add_argument("--layerwise-mtp", nargs=2, type=Path, metavar=("P_BEFORE", "P_AFTER"),
                        help="Pair two-node Mooncake PCP+EP and DP+EP logs and RDMA-tagged "
                             "metric windows. Preserve strict decode graph coverage.")
    parser.add_argument("--rdma-devices", nargs=2, metavar=("P_DEVICE", "D_DEVICE"),
                        help="Expected producer and consumer HCAs for --layerwise-mtp")
    parser.add_argument("--require-packed-mla", action="store_true",
                        help="Check FLASHMLA_SPARSE and fp8_ds_mla on both layerwise MTP endpoints")
    args = parser.parse_args(argv)
    if args.require_packed_mla and not args.layerwise_mtp:
        parser.error("--require-packed-mla requires --layerwise-mtp")
    if args.minimum_passed is not None and not 0 <= args.minimum_passed <= args.task_count:
        parser.error("--minimum-passed must be between 0 and --task-count")
    if args.mtp_layout in ("pp", "dcp"):
        if not args.tensor_parallel_size or args.tensor_parallel_size < 2:
            parser.error("--mtp-layout pp and dcp require --tensor-parallel-size >= 2")
        if args.mtp_layout == "dcp" and args.parallel_size and args.tensor_parallel_size % args.parallel_size:
            parser.error("DCP size must divide --tensor-parallel-size")
    elif args.tensor_parallel_size is not None:
        parser.error("--tensor-parallel-size requires --mtp-layout pp or dcp")
    if args.rdma_devices and not args.layerwise_mtp:
        parser.error("--rdma-devices requires --layerwise-mtp")
    if args.layerwise_mtp:
        if (args.mtp_layout or args.verify_dspark_receipts or args.expected_graph_mode
                or args.expected_frontend == "rust" or args.transfers_per_task not in (None, 1)):
            parser.error("--layerwise-mtp derives both Python graph modes and one transfer per task")
        if args.rdma_tx_counters or args.rdma_rx_counters:
            parser.error("--layerwise-mtp requires RDMA-tagged snapshots from vllm_metric_window "
                         "before --rdma-side and --rdma-device, not separate raw counters")
        if (not args.graph_logs or not args.mooncake_metrics or not args.draft_width
                or not args.parallel_size or args.parallel_size < 2 or not args.rdma_devices):
            parser.error("--layerwise-mtp requires --graph-logs, --mooncake-metrics, --draft-width, "
                         "--parallel-size >= 2 and --rdma-devices")
        if args.expected_decode_engines not in (None, args.parallel_size):
            parser.error("decode engine count conflicts with --parallel-size")
        args.expected_decode_engines = args.parallel_size
    if args.mtp_layout or args.layerwise_mtp:
        if not args.parallel_size or args.parallel_size < 2:
            parser.error("--mtp-layout requires --parallel-size >= 2")
        if args.mtp_layout and (not args.graph_logs or not args.speculative_metrics or not args.draft_width):
            parser.error("--mtp-layout requires --graph-logs, --speculative-metrics and --draft-width")
        if args.expected_graph_mode or args.expected_frontend == "rust":
            parser.error("--mtp-layout derives the graph mode for a Python API server")
        args.verify_chat_window = True
        args.expected_frontend = "python"
        args.require_active_decode_engines = True
        args.require_all_draft_positions = True
    elif args.parallel_size is not None:
        parser.error("--parallel-size requires --mtp-layout")
    elif bool(args.graph_logs) != bool(args.expected_graph_mode):
        parser.error("--graph-logs and --expected-graph-mode must be supplied together")
    if args.verify_chat_window and not args.graph_logs:
        parser.error("--verify-chat-window requires --graph-logs")
    if args.expected_frontend and not args.verify_chat_window:
        parser.error("--expected-frontend requires --verify-chat-window")
    if args.verify_dspark_receipts and not (args.verify_chat_window and args.mooncake_metrics
                                          and args.draft_width and args.expected_decode_engines):
        parser.error("--verify-dspark-receipts requires --verify-chat-window, --mooncake-metrics, "
                     "--draft-width and --expected-decode-engines")
    if args.prefill_logs and (args.layerwise_mtp or not args.graph_logs or not args.mooncake_metrics):
        parser.error("--prefill-logs requires --graph-logs and --mooncake-metrics without --layerwise-mtp")
    if args.graph_logs and args.mooncake_metrics and not (args.layerwise_mtp or args.prefill_logs):
        parser.error("Mooncake graph validation requires --prefill-logs or --layerwise-mtp")
    has_metrics = args.mooncake_metrics or args.speculative_metrics
    if args.speculative_metrics and args.draft_width is None:
        parser.error("--speculative-metrics requires --draft-width")
    if args.require_all_draft_positions and not (args.speculative_metrics or (
            args.mooncake_metrics and args.draft_width and args.expected_decode_engines)):
        parser.error("--require-all-draft-positions requires speculative metrics or "
                     "Mooncake metrics with --draft-width and --expected-decode-engines")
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
    if (args.require_active_decode_engines and args.expected_decode_engines is None
            and not args.mtp_layout):
        parser.error("--require-active-decode-engines requires --expected-decode-engines")
    return args


def inspect_layerwise_endpoint(start, end, *, model, side, size, draft_width, device,
                               task_count=DEFAULT_TASK_COUNT, require_packed_mla=False):
    """Validate a local log pair. Return counts, never requests or raw server logs."""
    from tools.vllm_model_suite import graph_evidence
    from tools.vllm_parallel_profile import _layerwise_packed_mla, _layerwise_workers

    workers = _layerwise_workers(start, model, side, size, draft_width, device, require_rdma=True)
    producer = side == "prefill"
    mode, override = resolve_graph_mode(start, end, "pcp" if producer else "dp", size)
    if producer and (override is None or mode != "PIECEWISE"):
        raise ValueError("expected Core 0.36 PCP graph override on the producer")
    graphs = graph_evidence(end, previous_log=start, expected_mode=mode, exclude_buffered_table=True)
    delta = end[len(start):]
    inventory = {}
    if require_packed_mla:
        if re.search(r"\battention[ \t]*\|[ \t]*\d+[ \t]*\|", delta):
            raise ValueError(f"{side} attention inventory changed during scoring")
        inventory["packed_mla"] = _layerwise_packed_mla(start, side, workers)
    if ("Initializing Mooncake Transfer Engine worker " in delta
            or "The Mooncake Transfer Engine is using " in delta):
        raise ValueError(f"Mooncake {side} worker or protocol changed during scoring")
    task_ids(task_count)
    window = _chat_window(delta, task_count, check_source=True)
    if window["verdict"] != "PASS":
        raise ValueError(f"invalid {side} chat window")
    _check_frontend("python", start, delta, window, graphs,
                    bootstrap_pid=workers[0] if producer else None)
    window["frontend"] = "python"
    _check_graph_rows(delta)
    hits = graphs["dispatches"]
    if producer:
        observed = bool(hits["PIECEWISE"]) and graphs["verdict"] == "PASS"
    else:
        batches = [b for b in graphs["batches"] if b["mode"] == "FULL"]
        width = 1 + draft_width
        observed = bool(batches) and all(
            b["tokens"] % width == b["padded"] % width == 0 for b in batches)
        # An external KV hit can leave only a fixed-width verify batch on D.
        # This does not prove PIECEWISE coverage or change the strict verdict.
        observed &= (graphs["verdict"] == "PASS"
                     or graphs.get("missing_dispatches_only") == ["PIECEWISE"])
    return dict(graphs=graphs, chat_window=window, core_pcp_restriction=override,
                role_dispatch="PASS" if observed and not hits["NONE"] else "FAIL", **inventory)


def _check_graph_rows(delta):
    """Reject malformed batches in a role-specific report."""
    from tools.vllm_model_suite import _core_graph_rows, parse_graph_row

    for row in _core_graph_rows(re.sub(r"\x1b\[[0-9;]*m", "", delta)):
        parse_graph_row(row)


def _log_pair(paths):
    return tuple(path.read_text(encoding="utf-8", errors="replace") for path in paths)


def _layerwise_rdma(metrics, run, devices, delta):
    """Verify hardware counters from the same four digest-bound metric snapshots."""
    from tools.vllm_metric_window import rdma_pair
    from tools.vllm_mooncake_probe import rdma_delta_bytes

    nodes = set()
    for key, side, counter, device, pair in (
        ("rdma_tx", "prefill", "port_xmit_data", devices[0], metrics[:2]),
        ("rdma", "decode", "port_rcv_data", devices[1], metrics[2:]),
    ):
        first, last = rdma_pair(*pair, run)
        if first.side != side or first.device != device:
            raise ValueError(f"unexpected {side} RDMA direction or device")
        if first.node in nodes:
            raise ValueError("two-node layerwise MTP requires distinct RDMA hosts")
        nodes.add(first.node)
        # Both sysfs port counters count groups of four octets.
        delta[key] = dict(side=side, counter=counter, device=device, port=first.port,
                          scope="port-wide", metric_round=run,
                          counter_bytes=rdma_delta_bytes(first.raw * 4, last.raw * 4, delta))


def validate(args):
    """Read a single window. Keep the report available even when a gate fails."""
    result = inspect_run(args.run, args.model, require_thinking=args.require_thinking,
                         require_reasoning_content=args.require_reasoning_content,
                         expected_generation=args.expected_generation, task_count=args.task_count)
    engines = args.expected_decode_engines
    mode = args.expected_graph_mode
    metrics = args.mooncake_metrics or args.speculative_metrics
    if args.graph_logs:
        before, after = _log_pair(args.graph_logs)
        if metrics:
            # Verify the same bytes that feed the counters. In PD the last
            # two snapshots belong to the decode endpoint.
            from tools.vllm_metric_window import verify_pair

            metrics = tuple(path.read_bytes() for path in metrics)
            result["metric_round"] = verify_pair(before, after, *metrics[-2:])
            if args.mooncake_metrics:
                start, end = _log_pair(args.layerwise_mtp or args.prefill_logs)
                if metrics[:2] == metrics[2:] or (start, end) == (before, after):
                    raise ValueError("prefill and decode require distinct endpoint captures")
                if verify_pair(start, end, *metrics[:2]) != result["metric_round"]:
                    raise ValueError("prefill and decode metric rounds differ")
    if args.mtp_layout:
        groups = {}
        if args.mtp_layout in TP_EP_AXES:
            groups = check_tp_ep_layout(before, after, args.model, args.mtp_layout, args.parallel_size,
                                        args.tensor_parallel_size, args.draft_width)
            engines = 1
        else:
            engines = check_layout(before, args.model, args.mtp_layout, args.parallel_size,
                                   args.draft_width)
        if args.expected_decode_engines not in (None, engines):
            raise ValueError("decode engine count conflicts with the verified MTP layout")
        mode, override = resolve_graph_mode(before, after, args.mtp_layout, args.parallel_size)
        result["parallel"] = dict(layout=args.mtp_layout, size=args.parallel_size,
                                  decode_engines=engines, expected_graph_mode=mode,
                                  core_pcp_restriction=override, **groups)
    decode_window = None
    if args.mooncake_metrics:
        result["mooncake"] = inspect_mooncake(
            metrics, draft_width=args.draft_width, task_count=args.task_count,
            transfers_per_task=1 if args.transfers_per_task is None else args.transfers_per_task,
            expected_decode_engines=args.expected_decode_engines,
            expected_model=args.model,
            output_lengths=[row["output_tokens"] for row in result["results"]],
            rdma_rx_counters=args.rdma_rx_counters, rdma_tx_counters=args.rdma_tx_counters,
            require_active_decode_engines=args.require_active_decode_engines,
            require_all_draft_positions=args.require_all_draft_positions,
        )
        if "request_window" not in result["mooncake"]:
            result["unverified_metrics"] = "Missing model and engine labels on Mooncake metrics"
        else:
            decode_window = result["mooncake"]["request_window"]["decode"]
        if args.prefill_logs:
            result["mooncake"]["prefill_chat_window"] = _prefill_chat_window(start, end, result["total"])
    elif args.speculative_metrics:
        result["speculative"] = inspect_speculative(
            metrics, model=args.model, draft_width=args.draft_width,
            output_lengths=[row["output_tokens"] for row in result["results"]],
            expected_decode_engines=engines or 1,
            require_active_decode_engines=args.require_active_decode_engines,
            require_all_draft_positions=args.require_all_draft_positions,
        )
        decode_window = result["speculative"]["request_window"]
    if args.layerwise_mtp:
        _layerwise_rdma(metrics, result["metric_round"], args.rdma_devices, result["mooncake"])
        config = dict(model=args.model, size=args.parallel_size, draft_width=args.draft_width,
                      task_count=args.task_count, require_packed_mla=args.require_packed_mla)
        p = inspect_layerwise_endpoint(start, end, side="prefill", device=args.rdma_devices[0], **config)
        d = inspect_layerwise_endpoint(before, after, side="decode", device=args.rdma_devices[1], **config)
        if result["mooncake"]["engines_checked"] != {"prefill": 1, "decode": args.parallel_size}:
            raise ValueError("layerwise MTP engine count mismatch")
        result["graphs"], result["chat_window"] = d["graphs"], d["chat_window"]
        ok = p["role_dispatch"] == d["role_dispatch"] == "PASS"
        result["layerwise"] = dict(size=args.parallel_size, draft_width=args.draft_width,
                                   rdma_devices=args.rdma_devices, prefill=p,
                                   decode_dispatch=d["role_dispatch"], role_dispatch="PASS" if ok else "FAIL")
        if args.require_packed_mla:
            result["layerwise"]["packed_mla"] = {
                "prefill": p.pop("packed_mla"), "decode": d["packed_mla"],
            }
    elif args.graph_logs:
        from tools.vllm_model_suite import graph_evidence

        result["graphs"] = graph_evidence(after, previous_log=before, expected_mode=mode,
                                          exclude_buffered_table=True)
        observed_rust = result["graphs"].get("source") == "worker_dispatch"
        delta = after[len(before):]
        selected = set(re.findall(r"Frontend selection: frontend=(rust|python)\b", before))
        if not (args.verify_chat_window or metrics):
            # Graph-only runs may lack HTTP logs. Honor Core's selection
            # when available without requiring it from old Python logs.
            for frontend in selected:
                _check_graph_source(frontend, delta, result["graphs"])
            if observed_rust:
                worker_dispatches(before, delta)
        else:
            window = _chat_window(delta, result["total"],
                                  check_source=bool(args.expected_frontend or metrics or observed_rust
                                                    or "rust" in selected))
            frontend = args.expected_frontend
            if not frontend and window.get("access_source"):
                # Infer the frontend from HTTP, independently of the graph producer.
                frontend = "rust" if window["access_source"] == "rust" else "python"
            if frontend and window["verdict"] == "PASS":
                try:
                    _check_frontend(frontend, before, delta, window, result["graphs"],
                                    decode_window=decode_window,
                                    require_active_decode_engines=args.require_active_decode_engines)
                except ValueError as exc:
                    window.update(verdict="FAIL", error=str(exc))
                else:
                    window["frontend"] = frontend
            result["chat_window"] = window
            if window["verdict"] != "PASS":
                result["unverified_graphs"] = result.pop("graphs")
            elif args.verify_dspark_receipts:
                from tools.vllm_mooncake_probe import dspark_receipt_window

                result["mooncake"]["dspark_receipts"] = dspark_receipt_window(
                    before, after, expected_requests=result["total"],
                    expected_decode_engines=args.expected_decode_engines,
                    prefill_logs=(start, end),
                )
                receipts = result["mooncake"]["dspark_receipts"]["requests_per_engine"]
                if receipts != result["mooncake"]["request_window"]["decode"]["requests_per_engine"]:
                    raise ValueError("DSpark receipts disagree with per-engine request deltas")
    return result


def passed(args, result):
    if "unverified_graphs" in result:
        raise ValueError(f"Unverified chat window: {result['chat_window']}")
    if args.graph_logs and result["graphs"]["verdict"] != "PASS":
        graphs = result["graphs"]
        details = ", ".join(graphs.get("coverage_issues", []))
        raise ValueError(f"Unexpected graph dispatches: {graphs['dispatches']} {details}".rstrip())
    if args.layerwise_mtp and result["layerwise"]["role_dispatch"] != "PASS":
        raise ValueError("missing layerwise PCP or fixed-width MTP decode graph evidence")
    return ("unverified_metrics" not in result and not result["truncated"] and not result["empty_answers"]
            and (args.minimum_passed is None or result["passed"] >= args.minimum_passed))


def main():
    args = parse_args()
    result = validate(args)
    print(json.dumps(result, indent=2))
    if not passed(args, result):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
