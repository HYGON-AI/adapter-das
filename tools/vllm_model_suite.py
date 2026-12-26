# SPDX-License-Identifier: Apache-2.0
"""Adapter L2: launch an owned vllm serve process and run four smoke gates."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import socket
import shutil
import subprocess
import sys
import sysconfig
import time
import urllib.error
import urllib.request
import uuid

from tools.vllm_upstream_gate import write_json
from tools.vllm_gate_process import install_sigterm_handler, terminate_owned_group

ROOT = Path(__file__).resolve().parents[1]
GATES = ("G1-launch", "G2-generation", "G3-precision", "G4-long")
DEFAULT_MANIFEST = ROOT / "tests/manifests/vllm_l2_models.json"


class SuiteError(ValueError):
    pass


def completion_text(response):
    try:
        choice = response["choices"][0]
        text = choice["message"]["content"]
        if choice["finish_reason"] != "stop" or not isinstance(text, str) or not text.strip():
            raise SuiteError("empty, incomplete or non-text completion")
        return text.strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise SuiteError("invalid chat completion") from exc


def long_answer_ok(response):
    text = completion_text(response)
    usage = response.get("usage")
    tokens = usage.get("prompt_tokens", 0) if isinstance(usage, dict) else 0
    return isinstance(tokens, int) and tokens >= 2048 and "BLUEBIRD42" in text


def require_free_port(port):
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError as exc:
            raise SuiteError(f"port {port} is already in use") from exc


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


# DCP reuses TP ranks. EP redistributes experts over existing ranks.
def worker_count(case):
    return case["tp"] * case.get("pp", 1) * case.get("pcp", 1)


WEIGHT_LOADING = ("default", "lazy", "eager", "prefetch", "multithread")


def startup_metrics(log, strategy, ready_seconds):
    """Use the slowest logged rank. Missing observations are not zeroes."""
    def slowest(pattern):
        return max((float(v) for v in re.findall(pattern, log)), default=None)

    markers = {
        "multithread": "Multi-thread loading shards",
        "prefetch": "Prefetching checkpoint files into page cache finished",
        "eager": "Loading safetensors checkpoint shards (eager)",
    }
    return {
        "requested": strategy,
        "observed": [k for k, marker in markers.items() if marker in log],
        "weights_s": slowest(r"Loading weights took (\d+(?:\.\d+)?) seconds"),
        "model_s": slowest(r"Model loading took [^\n]*? and (\d+(?:\.\d+)?) seconds"),
        "compile_s": slowest(r"torch\.compile took (\d+(?:\.\d+)?) s"),
        "ready_s": ready_seconds,
    }


def server_argv(case, path, port, model_name):
    command = [
        "vllm", "serve", str(path), "--served-model-name", model_name,
        "--host", "127.0.0.1", "--port", str(port),
        "--max-model-len", str(case.get("max_model_len", 8192)),
    ]
    # Preserve the shared fixture budget except when testing Core's default
    # concurrency. A limit of four hides failures at six and seven rows.
    if not case.get("verify_sampling"):
        command.extend(["--max-num-seqs", "4"])
    if case["tp"] > 1:
        command.extend(["--tensor-parallel-size", str(case["tp"])])
    if case.get("dtype", "auto") != "auto":
        command.extend(["--dtype", case["dtype"]])
    if "gpu_memory_utilization" in case:
        command.extend(["--gpu-memory-utilization", str(case["gpu_memory_utilization"])])
    if case.get("trust_remote_code"):
        command.append("--trust-remote-code")
    if case.get("python_text_only") and case.get("rust") is False:
        command.extend(["--limit-mm-per-prompt", '{"image":0,"video":0}'])
    if case.get("extensible_kv"):
        command.append("--enable-extensible-kv-cache")
    if case.get("numa_bind"):
        command.append("--numa-bind")
    if case.get("no_async_scheduling"):
        command.append("--no-async-scheduling")
    if case.get("eager"):
        command.append("--enforce-eager")
    elif case.get("verify_graphs"):
        # Let Core resolve the model's default mode, including downgrades.
        command.append("--cudagraph-metrics")
    for axis, flag in (("pp", "--pipeline-parallel-size"),
                       ("pcp", "--prefill-context-parallel-size"),
                       ("dcp", "--decode-context-parallel-size")):
        if case.get(axis, 1) > 1:
            command.extend([flag, str(case[axis])])
    loading = case.get("weight_loading", "default")
    if loading not in WEIGHT_LOADING:
        raise SuiteError(f"invalid weight loading strategy: {loading}")
    if loading == "multithread":
        command.extend(["--model-loader-extra-config", '{"enable_multithread_load":true}'])
    elif loading != "default":
        command.extend(["--safetensors-load-strategy", loading])
    for key in ("attention_backend", "moe_backend", "kv_cache_dtype", "linear_backend",
                "reasoning_parser"):
        if key in case:
            command.extend(["--" + key.replace("_", "-"), case[key]])
    if case.get("mtp"):
        command.extend(["--speculative-config", json.dumps(
            {"method": "mtp", "num_speculative_tokens": case["mtp"]})])
    if "kv_cache_memory_bytes" in case:
        command.extend(["--kv-cache-memory-bytes", str(case["kv_cache_memory_bytes"])])
    if case.get("enable_expert_parallel"):
        command.append("--enable-expert-parallel")
    return command


def serve_entrypoint():
    """Reject a stale CLI from another virtual environment before loading weights."""
    entry = shutil.which("vllm")
    if not entry:
        raise SuiteError("vllm CLI missing from PATH")
    if sys.prefix != sys.base_prefix:
        expected = Path(sys.executable).absolute().parent
        if Path(entry).absolute().parent != expected:
            raise SuiteError(f"vllm CLI {entry} does not belong to {expected}")
        # Copying a venv preserves the old interpreter in console scripts.
        # Compare bin directories before following the python symlink. Two
        # environments often share the same underlying executable.
        if Path(entry).is_file():
            with open(entry, "rb") as script:
                first = script.readline(4096)
            if first.startswith(b"#!") and first[2:].strip():
                interpreter = Path(os.fsdecode(first[2:].strip().split(maxsplit=1)[0]))
                if (interpreter.is_absolute() and interpreter.name.startswith("python")
                        and interpreter.parent != expected):
                    raise SuiteError(f"vllm CLI interpreter {interpreter} is outside {expected}")
        # A correct console script can still import a system copy from
        # PYTHONPATH. Only enforce a location when a local wheel is present,
        # since editable builds legitimately load from a source checkout.
        local = Path(sysconfig.get_path("purelib")) / "vllm" / "__init__.py"
        if local.is_file():
            spec = importlib.util.find_spec("vllm")
            origin = getattr(spec, "origin", None)
            if not origin or Path(origin).resolve() != local.resolve():
                raise SuiteError(f"installed vllm {local} shadowed by {origin}")
    return str(Path(entry).absolute())


class OwnedServer:
    """Never discover/terminate processes by name or port."""
    def __init__(self, command, log_path, env):
        self.command, self.log_path, self.env = command, Path(log_path), {**os.environ, **env}
        if list(command[:2]) == ["vllm", "serve"]:
            # The parent pytest/CI job can carry isolation settings. Exercise
            # installed entry points exactly as a clean CLI invocation would.
            self.env.pop("HCU_ADAPTER_HOST", None)
            self.env.pop("VLLM_PLUGINS", None)
        self.process = None
        self.log = None

    def __enter__(self):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = self.log_path.open("w", encoding="utf-8")
        try:
            self.process = subprocess.Popen(self.command, env=self.env, stdout=self.log,
                                            stderr=subprocess.STDOUT, start_new_session=os.name == "posix")
        except BaseException:
            self.log.close()
            raise
        return self

    def __exit__(self, *_):
        try:
            if self.process is not None:
                terminate_owned_group(self.process)
        finally:
            if self.log:
                self.log.close()


def http_json(base, path, payload=None, timeout=120):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    # Loopback validation must not inherit a corporate HTTP proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout) as response:
        value = json.load(response)
    if not isinstance(value, dict) or "error" in value:
        raise SuiteError("server returned an error or non-object response")
    return value


def wait_ready(server, base, model_name, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.process.poll() is not None:
            raise SuiteError(f"server exited during startup: {server.process.returncode}")
        try:
            response = http_json(base, "/v1/models", timeout=2)
            rows = response.get("data")
            if isinstance(rows, list) and any(isinstance(row, dict) and row.get("id") == model_name for row in rows):
                return
        except (OSError, ValueError):
            pass
        time.sleep(1)
    raise SuiteError("server readiness timeout")


def chat(base, name, prompt, *, thinking=False):
    response = http_json(base, "/v1/chat/completions", {
        "model": name, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "seed": 0, "max_tokens": 128,
        "chat_template_kwargs": {"enable_thinking": thinking},
    })
    if thinking:
        final = completion_text(response)
        message = response["choices"][0]["message"]
        reasoning = message.get("reasoning") or message.get("reasoning_content")
        if (not isinstance(reasoning, str) or not reasoning.strip()
                or "<think>" in final or "</think>" in final):
            raise SuiteError("reasoning was missing or mixed into the final answer")
        # Persist the final answer for comparison, not the reasoning transcript.
        message.pop("reasoning", None)
        message.pop("reasoning_content", None)
    return response


def runtime_evidence(case, log, model_config):
    """Require evidence from the engine, not just echoed CLI flags."""
    evidence = {}
    expected = case.get("expected_dtype")
    kv = case.get("kv_cache_dtype", "auto")
    if expected or kv != "auto":
        configs = [line for line in log.splitlines() if "Initializing a V1 LLM engine" in line]
        if not configs:
            raise SuiteError("missing engine precision evidence")
        for field, target in (("dtype", expected), ("kv_cache_dtype", kv)):
            if not target or target == "auto":
                continue
            prefix = r"torch\." if field == "dtype" else ""
            pattern = re.compile(r"\b" + field + "=" + prefix + re.escape(target) + r"(?=,|\s|$)")
            if not all(pattern.search(line) for line in configs):
                raise SuiteError(f"engine config did not confirm {field}={target}")
            evidence[field] = target
    if "rust" in case:
        frontend = "rust" if case["rust"] else "python"
        if not re.search(r"Frontend selection: frontend=" + frontend + r"\b", log):
            raise SuiteError(f"missing {frontend} frontend selection")
        if frontend == "rust" and "Launching Rust frontend" not in log:
            raise SuiteError("Rust frontend launch missing")
        evidence["frontend"] = frontend
    if case.get("extensible_kv"):
        match = re.search(r"Extended KV cache to ([0-9,]+) blocks", log)
        if not match or int(match[1].replace(",", "")) < 1:
            raise SuiteError("no KV extension recorded after warmup")
        evidence["extended_blocks"] = int(match[1].replace(",", ""))
    if case.get("numa_bind"):
        match = re.search(r"Launching EngineCore .*?numactl .*?--cpunodebind=([0-9,]+).*?--membind=([0-9,]+)", log)
        if not match:
            raise SuiteError("strict CPU and memory binding not recorded")
        evidence["numa_cpu_nodes"], evidence["numa_memory_nodes"] = match.groups()
    if case.get("awq"):
        quant = model_config.get("quantization_config") or {}
        if quant.get("quant_method") != "awq" or quant.get("bits") != 4:
            raise SuiteError("expected a 4-bit AWQ checkpoint")
        match = re.search(r"linear\s*\|\s*([1-9][0-9]*)\s*\|\s*TritonW4A16LinearKernel\b", log)
        if not match:
            raise SuiteError("no Triton AWQ linear layers recorded")
        evidence["triton_w4a16_layers"] = int(match[1])
    return evidence


def mtp_evidence(case, log, metrics):
    """Check the engine configuration and counters of this suite's private server."""
    pp, width = case.get("pp", 1), case["mtp"]
    lines = [line for line in log.splitlines() if "Initializing a V1 LLM engine" in line]
    config = rf"speculative_config=SpeculativeConfig\(method='mtp',[^)]*\bnum_spec_tokens={width}\b"
    if not lines or not all(re.search(config, line) and re.search(
            rf"\bpipeline_parallel_size={pp}\b", line) for line in lines):
        raise SuiteError("engine did not select the requested PP and MTP configuration")
    ranks = sorted({int(rank) for rank in re.findall(r"(?:Worker_PP|PP rank )(\d+)\b", log)})
    if pp > 1 and ranks != list(range(pp)):
        raise SuiteError("missing pipeline ranks")
    counts = {}
    positions = {}
    pattern = re.compile(
        r"vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens|accepted_tokens_per_pos)"
        r"_total(?:\{(.*)\})?\s+(\S+)"
    )
    for line in metrics.splitlines():
        match = pattern.fullmatch(line)
        if not match:
            continue
        key, labels, value = match.groups()
        count = float(value)
        if not count.is_integer() or count < 0:
            raise SuiteError("invalid speculation counter")
        if key == "accepted_tokens_per_pos":
            pos = re.search(r'(?:^|,)\s*position="(\d+)"(?:,|$)', labels or "")
            if not pos:
                raise SuiteError("missing speculation position")
            index = int(pos[1])
            positions[index] = positions.get(index, 0) + int(count)
        else:
            counts[key] = counts.get(key, 0) + int(count)
    if (not 0 < counts.get("accepted_tokens", 0) <= counts.get("draft_tokens", 0)
            <= width * counts.get("drafts", 0)
            or set(positions) != set(range(width))
            or sum(positions.values()) != counts["accepted_tokens"]):
        raise SuiteError("missing or inconsistent MTP counters")
    return {**counts, "accepted_by_position": [positions[i] for i in range(width)], "pp_ranks": ranks}


def check_mtp(case, server, output, base):
    deadline = time.monotonic() + 35
    while True:
        try:
            with urllib.request.urlopen(base + "/metrics", timeout=5) as response:
                metrics = response.read().decode()
            return mtp_evidence(case, (output / "server.log").read_text(errors="replace"), metrics)
        except (ValueError, OSError):
            if server.process.poll() is not None or time.monotonic() >= deadline:
                raise
        time.sleep(1)


def auto_fit_evidence(models, name, log):
    """Use the served value after warmup, including any extensible KV re-fit."""
    lengths = [row.get("max_model_len") for row in models.get("data", [])
               if isinstance(row, dict) and row.get("id") == name]
    if len(lengths) != 1 or type(lengths[0]) is not int or lengths[0] <= 0:
        raise SuiteError("missing or ambiguous served max_model_len")
    decisions = [line.strip() for line in log.splitlines()
                 if "Auto-fit max_model_len:" in line or "reduced max_model_len from" in line]
    if not decisions:
        raise SuiteError("missing engine auto-fit decision")
    return {"requested": -1, "served": lengths[0], "decisions": decisions}


def graph_evidence(log, *, expected_mode="FULL_AND_PIECEWISE", previous_log=None):
    """Parse Core's runtime table. Startup flags and capture alone are insufficient."""
    capture = "Graph capturing finished in "
    captured = capture in log
    if previous_log is not None:
        if not previous_log or not log.startswith(previous_log):
            raise SuiteError("graph logs do not belong to the same append-only run")
        log = log[len(previous_log):]
        if capture not in previous_log or capture in log:
            raise SuiteError("graph window requires a stable, already captured service")
    log = re.sub(r"\x1b\[[0-9;]*m", "", log)
    modes = re.findall(r"- Mode: (?:CUDAGraphMode\.)?([A-Z_]+)", log)
    counts = dict.fromkeys(("FULL", "PIECEWISE", "NONE"), 0)
    rows = re.findall(
        r"\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(-?\d+)\s*\|\s*"
        r"(?:CUDAGraphMode\.)?(FULL|PIECEWISE|NONE)\s*\|\s*(\d+)\s*\|",
        log.partition("**CUDAGraph Stats:**")[2],
    )
    for actual, padded, padding, mode, count in rows:
        if int(actual) > 0 and int(padded) == int(actual) + int(padding) and int(padding) >= 0:
            counts[mode] += int(count)
    expected = {"FULL_AND_PIECEWISE": {"FULL", "PIECEWISE"},
                "PIECEWISE": {"PIECEWISE"}, "FULL": {"FULL"}}
    if expected_mode not in expected:
        raise SuiteError("unsupported graph mode")
    used = {key for key in ("FULL", "PIECEWISE") if counts[key] > 0}
    ready = captured and set(modes) == {expected_mode} and used == expected[expected_mode]
    return {"captured": captured, "modes": sorted(set(modes)), "dispatches": counts,
            "verdict": "PASS" if ready else "FAIL"}


def exercise_graphs(base, name):
    """Use short prefills below the capture limit, with changing inputs."""
    outputs = []
    for prompt in ("1 + 2 =", "4 + 5 ="):
        response = http_json(base, "/v1/completions", {
            "model": name, "prompt": prompt, "temperature": 0, "max_tokens": 4,
        })
        choices = response.get("choices")
        if not choices or not isinstance(choices[0].get("text"), str) or not choices[0]["text"]:
            raise SuiteError("missing completion on graph probe")
        outputs.append(choices[0]["text"])
    return outputs


def exercise_sampling(base, name):
    """Vary batch width after KV warmup and require every completion to finish."""
    evidence = []
    for turn, count in enumerate((8, 7, 6, 1, 8)):
        prompts = [f"Round {turn}, row {i}. Count from 1 to 100:" for i in range(count)]
        response = http_json(base, "/v1/completions", {
            "model": name, "prompt": prompts, "temperature": 0.6, "seed": 0,
            "top_k": 20, "top_p": 0.95, "ignore_eos": True, "max_tokens": 32,
        })
        choices = response.get("choices") or []
        tokens = (response.get("usage") or {}).get("completion_tokens")
        if (len(choices) != count or tokens != 32 * count
                or any(not isinstance(c, dict) or type(c.get("index")) is not int
                       or c.get("finish_reason") != "length"
                       or not isinstance(c.get("text"), str) or not c["text"].strip()
                       for c in choices)
                or {c["index"] for c in choices} != set(range(count))):
            raise SuiteError(f"incomplete sampling response for {count} prompts")
        evidence.append({"prompts": count, "completion_tokens": tokens})
    return evidence


def wait_graph_metrics(log_file, process, timeout=30):
    deadline = time.monotonic() + timeout
    while True:
        evidence = graph_evidence(log_file.read_text(errors="replace"))
        if (evidence["verdict"] == "PASS" or time.monotonic() >= deadline
                or process.poll() is not None):
            return evidence
        time.sleep(1)


def _paired_gates(first, second):
    left, right = first["gates"], second["gates"]
    return {key: "PASS" if left.get(key) == right.get(key) == "PASS" else "FAIL"
            for key in (*GATES, "MTP", "sampling")
            if key in GATES or key in left or key in right}


def compare_graphs(eager, default):
    """Check graph coverage and deterministic probe parity for the same model."""
    gates = _paired_gates(eager, default)
    same_config = bool(eager.get("model_config_sha256")) and (
        eager["model_config_sha256"] == default.get("model_config_sha256"))
    probes = eager.get("graph_probes")
    parity = bool(probes) and len(probes) == 2 and probes == default.get("graph_probes")
    evidence = default.get("graphs", {})
    matched = {}
    for gate in GATES[1:]:
        pair = [r.get("responses", {}).get(gate, {}) for r in (eager, default)]
        tokens = [r.get("usage", {}).get("prompt_tokens") for r in pair]
        if not (type(tokens[0]) is int and tokens[0] > 0 and tokens[0] == tokens[1]):
            gates[gate] = "FAIL"
        matched[gate] = bool(pair[0].get("choices")) and pair[0]["choices"] == pair[1].get("choices")
    gates["G5-graph"] = "PASS" if (same_config and parity and evidence.get("verdict") == "PASS") else "FAIL"
    ok = eager["verdict"] == default["verdict"] == "PASS" and set(gates.values()) == {"PASS"}
    return {"gates": gates, "verdict": "PASS" if ok else "FAIL", "graphs": evidence,
            "same_model_config": same_config, "probe_parity": parity, "identical_choices": matched}


def has_fp8_weights(path):
    """Inspect checkpoint metadata, never infer weights from compute or KV dtype."""
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    for section in (config, config.get("text_config") or {}):
        quant = section.get("quantization_config") or {}
        if str(quant.get("quant_method")).lower() in {"fp8", "modelopt_fp8", "fbgemm_fp8"}:
            return True
        for group in (quant.get("config_groups") or {}).values():
            weights = group.get("weights") or {}
            if weights.get("type") == "float" and weights.get("num_bits") == 8:
                return True

    # Some exporters only record the compute dtype. Read shard headers without
    # loading tensors or initializing a device in the CI parent process.
    from safetensors import SafetensorError, safe_open
    for shard in sorted(path.glob("*.safetensors")):
        try:
            with safe_open(shard, framework="np") as tensors:
                for key in tensors.keys():
                    if tensors.get_slice(key).get_dtype().startswith("F8"):
                        return True
        except SafetensorError as exc:
            raise SuiteError(f"cannot inspect checkpoint shard {shard}: {exc}") from exc
    return False


def check_placement(path, env, workers):
    if not has_fp8_weights(path):
        return False
    # Match the serving process's device remapping and check every rank.
    probe = subprocess.run(
        [sys.executable, "-c",
         "import json, torch; print(json.dumps([torch.cuda.get_device_properties(i)"
         ".gcnArchName.split(':')[0] for i in range(torch.cuda.device_count())]))"],
        env={**os.environ, **env}, capture_output=True, text=True, timeout=120,
    )
    if probe.returncode or not probe.stdout.strip():
        raise SuiteError(f"cannot verify FP8 weight placement: {probe.stderr[-500:]}")
    arches = json.loads(probe.stdout.splitlines()[-1])
    if arches != ["gfx938"] * workers:
        raise SuiteError(f"FP8 weights require gfx938 on all {workers} ranks, found {arches}")
    return True


def run_case(case, model_root, output, *, devices, startup_timeout=1500, port=None,
             _command_builder=server_argv, observe=False, baseline=None, gsm8k=None):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    result = {"id": case["id"], "gates": dict.fromkeys(GATES, "FAIL"), "verdict": "FAIL",
              "framework": "vllm", "layer": "L2", "accuracy_scope": "smoke-anchors-only"}
    try:
        root = Path(model_root).resolve()
        path = (root / case["path"]).resolve()
        if not path.is_relative_to(root) or not (path / "config.json").is_file():
            raise SuiteError(f"local checkpoint missing or outside model root: {path}")
        workers = worker_count(case)
        if len(devices) < workers:
            raise SuiteError("insufficient explicitly assigned devices")
        port = free_port() if port is None else port
        require_free_port(port)
        name = "ci-" + case["id"] + "-" + uuid.uuid4().hex
        command = _command_builder(case, path, port, name)
        if list(command[:2]) == ["vllm", "serve"]:
            result["executable"] = serve_entrypoint()
            result["python"] = sys.executable
        result.update(tp=case["tp"], enable_expert_parallel=case.get("enable_expert_parallel", False))
        result.update(command=command, model_path=str(path), devices=devices[:workers], served_model_name=name,
                      model_config_sha256=hashlib.sha256((path/"config.json").read_bytes()).hexdigest())
        visibility = ",".join(map(str, devices[:workers]))
        env = {"HIP_VISIBLE_DEVICES": visibility, "CUDA_VISIBLE_DEVICES": visibility,
               "VLLM_ENGINE_READY_TIMEOUT_S": str(startup_timeout), "HF_HUB_OFFLINE": "1"}
        if list(command[:2]) == ["vllm", "serve"]:
            result["fp8_weights"] = check_placement(path, env, workers)
        if "rust" in case:
            env["VLLM_USE_RUST_FRONTEND"] = "1" if case["rust"] else "0"
        result["rust_requested"] = case.get("rust", False)
        result["workers"] = workers
        base = f"http://127.0.0.1:{port}"
        started = time.monotonic()
        with OwnedServer(command, output/"server.log", env) as server:
            result["pid"] = server.process.pid
            ready = None
            try:
                wait_ready(server, base, name, startup_timeout)
                ready = round(time.monotonic() - started, 3)
            finally:
                result["startup"] = startup_metrics(
                    (output/"server.log").read_text(errors="replace"),
                    case.get("weight_loading", "default"), ready,
                )
            if ("rust" in case or case.get("expected_dtype") or case.get("kv_cache_dtype", "auto") != "auto"
                    or any(case.get(k) for k in ("numa_bind", "extensible_kv", "awq"))):
                result["runtime"] = runtime_evidence(
                    case, (output/"server.log").read_text(errors="replace"),
                    json.loads((path/"config.json").read_text()),
                )
            if case.get("max_model_len") == -1:
                result["context_length"] = auto_fit_evidence(
                    http_json(base, "/v1/models"), name, (output/"server.log").read_text(errors="replace"))
            result["gates"]["G1-launch"] = "PASS"
            # Warmup is not counted as validation.
            thinking = bool(case.get("reasoning_parser"))
            completion_text(chat(base, name, "Say hello in one short sentence.", thinking=thinking))
            requests = [
                ("G2-generation", "Write one short sentence about the ocean.", lambda r: len(completion_text(r)) >= 4),
                ("G3-precision", "What is 2 + 2? Answer with the number only.",
                 lambda r: bool(re.fullmatch(r"4[.!]?", completion_text(r)))),
                ("G4-long", "The secret passphrase is BLUEBIRD42.\n" +
                 ("Paris is the capital of France. The Seine divides the city into the Left Bank and the Right Bank.\n" * 180) +
                 "What is the secret passphrase? Reply with the passphrase only.", long_answer_ok),
            ]
            result["responses"] = {}
            for gate, prompt, judge in requests:
                try:
                    response = chat(base, name, prompt, thinking=thinking)
                    result["responses"][gate] = response
                    result["gates"][gate] = "PASS" if judge(response) else "FAIL"
                except (OSError, ValueError, TypeError) as exc:
                    result.setdefault("errors", {})[gate] = str(exc)
            if case.get("verify_sampling"):
                result["gates"]["sampling"] = "FAIL"
                result["sampling"] = exercise_sampling(base, name)
                result["gates"]["sampling"] = "PASS"
            if case.get("mtp"):
                result["gates"]["MTP"] = "FAIL"
                result["speculation"] = check_mtp(case, server, output, base)
                result["gates"]["MTP"] = "PASS"
            if case.get("verify_graphs"):
                result["graph_probes"] = exercise_graphs(base, name)
                if not case.get("eager"):
                    result["graphs"] = wait_graph_metrics(output/"server.log", server.process)
                    result["gates"]["G5-graph"] = result["graphs"]["verdict"]
            if observe:
                from tools import vllm_observation

                result["custom_ops"] = os.environ.get("VLLM_HCU_USE_CUSTOM_OPS")

                def ask(prompt):
                    response = chat(base, name, prompt, thinking=thinking)
                    return completion_text(response), response["usage"]

                try:
                    result["observation"] = vllm_observation.observe(ask)
                    if gsm8k is not None:
                        def complete(prompt):
                            response = http_json(base, "/v1/completions", {
                                "model": name, "prompt": prompt, "max_tokens": 512,
                                "temperature": 0, "add_special_tokens": False,
                            }, timeout=600)
                            return response["choices"][0]

                        result["observation"]["gsm8k"] = vllm_observation.gsm8k(gsm8k, complete)
                except (OSError, ValueError, TypeError, KeyError, IndexError, ZeroDivisionError) as exc:
                    result["observation_error"] = str(exc)
            if server.process.poll() is not None:
                raise SuiteError("server exited before validation finished")
        result["verdict"] = "PASS" if all(state == "PASS" for state in result["gates"].values()) else "FAIL"
        if observe and baseline is not None and "observation_error" not in result:
            try:
                previous = json.loads((baseline / case["id"] / "result.json").read_text())
                result["comparison"] = vllm_observation.compare(previous, result)
            except (OSError, ValueError, TypeError, OverflowError) as exc:
                result["observation_error"] = str(exc)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        result["error"] = str(exc)
    finally:
        write_json(output/"result.json", result)
    return result


def load_models(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or not data.get("models"):
        raise SuiteError("invalid or empty model manifest")
    ids = set()
    for model in data["models"]:
        mid, path, tp = model.get("id", ""), model.get("path", ""), model.get("tp")
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", mid) or mid in ids:
            raise SuiteError("invalid or duplicate model id")
        parts = Path(path)
        if not path or parts.is_absolute() or ".." in parts.parts or "\\" in path or type(tp) is not int or not 1 <= tp <= 8:
            raise SuiteError(f"invalid local checkpoint or TP: {mid}")
        length = model.get("max_model_len", 8192)
        if type(length) is not int or (length < 1 and length != -1):
            raise SuiteError(f"invalid context length: {mid}")
        if "kv_cache_memory_bytes" in model:
            budget = model["kv_cache_memory_bytes"]
            if type(budget) is not int or budget <= 0:
                raise SuiteError(f"invalid KV cache byte budget: {mid}")
        for axis in ("pp", "pcp", "dcp", "mtp"):
            value = model.get(axis, 1)
            if type(value) is not int or value < 1:
                raise SuiteError(f"invalid {axis} width: {mid}")
        if tp % model.get("dcp", 1) or worker_count(model) > 8:
            raise SuiteError(f"invalid single-node topology: {mid}")
        if model.get("extensible_kv") and "kv_cache_memory_bytes" in model:
            raise SuiteError(f"fixed budget disables extensible KV cache: {mid}")
        utilization = model.get("gpu_memory_utilization", 0.80)
        if type(utilization) not in (int, float) or not 0 < utilization <= 1:
            raise SuiteError(f"invalid GPU memory utilization: {mid}")
        if model.get("dtype", "auto") not in ("bfloat16", "half", "auto"):
            raise SuiteError(f"invalid dtype: {mid}")
        if "expected_dtype" in model:
            expected = model["expected_dtype"]
            if expected not in ("bfloat16", "float16", "float32"):
                raise SuiteError(f"invalid expected model dtype: {mid}")
            requested = model.get("dtype", "auto")
            if requested != "auto" and expected != ("float16" if requested == "half" else requested):
                raise SuiteError(f"conflicting model dtypes: {mid}")
        for flag in ("eager", "rust", "extensible_kv", "numa_bind", "awq", "trust_remote_code",
                     "verify_sampling", "python_text_only", "no_async_scheduling"):
            if flag in model and type(model[flag]) is not bool:
                raise SuiteError(f"invalid {flag} flag: {mid}")
        for key, choices in (
            ("attention_backend", ("FLASH_ATTN", "FLASHMLA", "FLASHMLA_SPARSE",
                                   "TRITON_ATTN", "TRITON_MLA")),
            ("moe_backend", ("auto", "aiter", "triton", "deep_gemm")),
            ("linear_backend", ("auto", "boltops")),
            ("reasoning_parser", ("glm45", "glm47", "qwen3", "deepseek_r1")),
            ("weight_loading", WEIGHT_LOADING),
            ("kv_cache_dtype", ("auto", "fp8_e4m3", "fp8_e5m2", "fp8_ds_mla")),
        ):
            if key in model and model[key] not in choices:
                raise SuiteError(f"invalid {key}: {mid}")
        if (model.get("attention_backend") == "FLASHMLA_SPARSE"
                and model.get("kv_cache_dtype") == "fp8_e5m2"):
            raise SuiteError(f"packed sparse MLA does not encode E5M2: {mid}")
        ep = model.get("enable_expert_parallel", False)
        if type(ep) is not bool or (ep and tp * model.get("pcp", 1) < 2):
            raise SuiteError(f"invalid expert parallel settings: {mid}")
        ids.add(mid)
    return data["models"]


def compare_frontends(first, second):
    """Both servers must pass. Report free-text differences separately."""
    gates = _paired_gates(first, second)
    same_config = (first.get("model_config_sha256") is not None and
                   first["model_config_sha256"] == second.get("model_config_sha256"))
    observed = [r.get("runtime", {}).get("frontend") for r in (first, second)]
    if not same_config or observed != ["python", "rust"]:
        gates["G1-launch"] = "FAIL"
    comparisons = {}
    for gate in GATES[1:]:
        left, right = (r.get("responses", {}).get(gate, {}) for r in (first, second))
        counts = [response.get("usage", {}).get("prompt_tokens") for response in (left, right)]
        comparisons[gate] = {"prompt_tokens": counts,
                             "identical_choices": bool(left) and left.get("choices") == right.get("choices")}
        if not all(type(count) is int and count > 0 for count in counts) or counts[0] != counts[1]:
            gates[gate] = "FAIL"
    passed = first["verdict"] == second["verdict"] == "PASS" and all(v == "PASS" for v in gates.values())
    return {"gates": gates, "verdict": "PASS" if passed else "FAIL",
            "frontends": observed, "same_model_config": same_config, "comparison": comparisons}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*")
    pair = parser.add_mutually_exclusive_group()
    pair.add_argument("--compare-graphs", action="store_true",
                      help="compare eager with Core defaults and require FULL and PIECEWISE runtime dispatches")
    pair.add_argument("--compare-frontends", action="store_true",
                        help="run the same cases sequentially with Python and Rust")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model-root", type=Path, default=Path("/public/opendas/DL_DATA/llm-models"))
    parser.add_argument("--out", type=Path, default=Path("results/vllm-l2"))
    parser.add_argument("--devices", default="0")
    parser.add_argument("--startup-timeout", type=int, default=1500)
    parser.add_argument("--no-async-scheduling", action="store_true",
                        help="repeat the same case using Core's synchronous scheduler")
    parser.add_argument("--weight-loading", choices=WEIGHT_LOADING,
                        help="override checkpoint IO only; never changes CUDA graph mode")
    parser.add_argument("--observe", action="store_true", help="record accuracy and latency canaries")
    parser.add_argument("--baseline", type=Path, help="previous observation output directory")
    parser.add_argument("--gsm8k", type=Path, help="local main/test JSONL for --observe")
    args = parser.parse_args(argv)
    if args.gsm8k and not args.observe:
        parser.error("--gsm8k requires --observe")
    if args.baseline and (not args.observe or args.baseline.resolve() == args.out.resolve()):
        parser.error("--baseline requires --observe and a separate previous output directory")
    if (args.compare_frontends or args.compare_graphs) and args.observe:
        parser.error("paired runs and baseline observation require separate output directories")
    cases = load_models(args.manifest)
    ids = args.models or [case["id"] for case in cases]
    if len(ids) != len(set(ids)) or set(ids) - {case["id"] for case in cases}:
        parser.error("unknown or duplicate model ids")
    if (not re.fullmatch(r"(?:0|[1-9]\d*)(?:,(?:0|[1-9]\d*))*", args.devices)
            or len(set(args.devices.split(','))) != len(args.devices.split(','))):
        parser.error("devices must be unique explicit numeric IDs")
    devices = list(map(int, args.devices.split(',')))
    summary = {"framework": "vllm", "layer": "L2", "models": {}, "items": {}, "verdict": "FAIL"}
    try:
        summary["packages"] = {key: importlib.metadata.version(key) for key in ("vllm", "hcu-adapter", "torch")}
        for mid in ids:
            case = next(case for case in cases if case["id"] == mid)
            if args.no_async_scheduling:
                case = dict(case, no_async_scheduling=True)
            if args.weight_loading is not None:
                case = dict(case, weight_loading=args.weight_loading)
            if args.compare_graphs:
                runs = [run_case(dict(case, eager=eager, verify_graphs=True), args.model_root,
                                 args.out/mid/name, devices=devices, startup_timeout=args.startup_timeout)
                        for name, eager in (("eager", True), ("default", False))]
                result = compare_graphs(*runs)
                write_json(args.out/mid/"result.json", result)
            elif args.compare_frontends:
                pair = [run_case(dict(case, rust=rust), args.model_root, args.out/mid/name,
                                 devices=devices, startup_timeout=args.startup_timeout)
                        for name, rust in (("python", False), ("rust", True))]
                result = compare_frontends(*pair)
                write_json(args.out/mid/"result.json", result)
            else:
                result = run_case(case, args.model_root, args.out/mid, devices=devices, startup_timeout=args.startup_timeout,
                                  observe=args.observe, baseline=args.baseline, gsm8k=args.gsm8k)
            if args.observe:
                recorded = "observation" in result and "observation_error" not in result
                status = "RECORDED" if recorded else "FAIL"
                summary.setdefault("observations", {})[mid] = status
                print(f"VLLM-OBSERVE: {mid} {status}", flush=True)
            summary["models"][mid] = result["gates"]
            summary["items"][mid] = result["verdict"]
            print(f"VLLM-L2: {mid} {result['verdict']}", flush=True)
        summary["verdict"] = "PASS" if all(value == "PASS" for value in summary["items"].values()) else "FAIL"
    except (OSError, ValueError, importlib.metadata.PackageNotFoundError) as exc:
        summary["error"] = str(exc)
    finally:
        # Missing observation evidence fails the job while keeping L2 items intact.
        if args.observe and any(summary.get("observations", {}).get(mid) != "RECORDED" for mid in ids):
            summary["verdict"] = "FAIL"
        write_json(args.out/"summary.json", summary)
    return int(summary["verdict"] != "PASS")


if __name__ == "__main__":
    install_sigterm_handler()
    raise SystemExit(main())
