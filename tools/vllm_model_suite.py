# SPDX-License-Identifier: Apache-2.0
"""Adapter L2: launch an owned vllm serve process and run four smoke gates."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import socket
import shutil
import subprocess
import sys
import sysconfig
import time
import tokenize
import urllib.error
import urllib.request
import uuid

from tools.vllm_upstream_gate import write_json
from tools.vllm_gate_process import install_sigterm_handler, terminate_owned_group
from tools.vllm_output_diagnostics import truncation_status

ROOT = Path(__file__).resolve().parents[1]
GATES = ("G1-launch", "G2-generation", "G3-precision", "G4-long")
GRAPH_PROMPTS = ("1 + 2 =", "4 + 5 =")
GRAPH_BUDGET = 4
RMS_KERNEL = {"ir_op_priority": {"rms_norm": ["vllm_c"], "fused_add_rms_norm": ["vllm_c"]}}
SINGLE_RMS_KERNELS = {
    "rms-only-vllm-c": {"ir_op_priority": {"rms_norm": ["vllm_c"]}},
    "fused-rms-only-vllm-c": {"ir_op_priority": {"fused_add_rms_norm": ["vllm_c"]}},
}
SILU_CONFIG = {"custom_ops": ["+silu_and_mul"]}
SILU_ROPE_CONFIG = {"custom_ops": ["+silu_and_mul", "+rotary_embedding"]}
PAIRED_OP_CONFIGS = (SILU_CONFIG, SILU_ROPE_CONFIG)
PREFILL_SIZES = "prefill_cudagraph_capture_token_sizes"
DEFAULT_CHAT_MAX_TOKENS = 128
DEFAULT_MANIFEST = ROOT / "tests/manifests/vllm_l2_models.json"


class SuiteError(ValueError):
    pass


def completion_text(response):
    try:
        choice = response["choices"][0]
        if choice["finish_reason"] == "length":
            usage = response.get("usage")
            count = usage.get("completion_tokens") if isinstance(usage, dict) else None
            if type(count) is not int or count < 0:
                count = "unknown"
            status = truncation_status(choice.get("message"))
            raise SuiteError(f"truncated completion (finish_reason=length, completion_tokens={count}, {status})")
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


def _paired_ops(config):
    """Only the operator overrides apply to both eager and graph launches."""
    if not isinstance(config, dict):
        return None
    shared = {key: value for key, value in config.items() if key != PREFILL_SIZES}
    return shared if shared in PAIRED_OP_CONFIGS else None


def server_argv(case, path, port, model_name):
    command = [
        "vllm", "serve", str(path), "--served-model-name", model_name,
        "--host", "127.0.0.1", "--port", str(port),
        "--max-model-len", str(case.get("max_model_len", 8192)),
    ]
    # Leave scheduling to Core unless a case explicitly exercises a capacity.
    if "max_num_seqs" in case:
        command.extend(["--max-num-seqs", str(case["max_num_seqs"])])
    if "prefix_match_unit" in case:
        command.extend(["--prefix-match-unit", str(case["prefix_match_unit"])])
    if case.get("enable_mamba_shared_prefix_checkpoint"):
        command.append("--enable-mamba-shared-prefix-checkpoint")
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
    if case.get("performance_mode"):
        command.extend(["--performance-mode", case["performance_mode"]])
    if case.get("hf_overrides"):
        # Keep the output projection identical across both launches.
        command.extend(["--hf-overrides", json.dumps(case["hf_overrides"])])
    if case.get("kernel_config"):
        command.extend(["--kernel-config", json.dumps(case["kernel_config"])])
    compiler = case.get("compilation_config")
    paired = _paired_ops(compiler)
    if paired:
        command.extend(["--compilation-config", json.dumps(paired if case.get("eager") else compiler)])
    if case.get("eager"):
        command.append("--enforce-eager")
    elif case.get("verify_graphs"):
        # Let Core resolve graph mode even when isolating the compiler backend.
        command.append("--cudagraph-metrics")
        if compiler and not paired:
            command.extend(["--compilation-config", json.dumps(compiler)])
        if case.get("rust"):
            # Rust does not emit the Python API server's periodic graph table.
            command.extend(["--worker-extension-cls", "tools.vllm_graph_worker.GraphDispatchWorker"])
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
    if "tool_probe" in case:
        command.extend(["--enable-auto-tool-choice", "--tool-call-parser", case["tool_probe"]["parser"]])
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
            if "--worker-extension-cls" in command:
                idx = command.index("--worker-extension-cls") + 1
                if list(command[idx:idx + 1]) == ["tools.vllm_graph_worker.GraphDispatchWorker"]:
                    # A standalone CLI subprocess does not inherit python -m's sys.path.
                    root = str(Path(__file__).resolve().parents[1])
                    paths = self.env.get("PYTHONPATH", "").split(os.pathsep)
                    self.env["PYTHONPATH"] = os.pathsep.join([root, *(p for p in paths if p and p != root)])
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


def arithmetic_answer_ok(response):
    return bool(re.fullmatch(r"4[.!]?", completion_text(response)))


def chat(base, name, prompt, *, thinking=False, max_tokens=DEFAULT_CHAT_MAX_TOKENS,
         model_sampling=False):
    payload = {
        "model": name, "messages": [{"role": "user", "content": prompt}],
        "seed": 0, "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    # Let the server resolve the checkpoint's generation defaults on opt-in.
    if not model_sampling:
        payload["temperature"] = 0
    # Non-streaming reasoning can exhaust the short HTTP deadline before
    # the first byte, particularly under eager decoding with a large budget.
    timeout = 600 if thinking and max_tokens > DEFAULT_CHAT_MAX_TOKENS else 120
    response = http_json(base, "/v1/chat/completions", payload, timeout=timeout)
    # Reject truncation before storing the response, including non-thinking cases.
    final = completion_text(response)
    if thinking:
        message = response["choices"][0]["message"]
        reasoning = message.get("reasoning") or message.get("reasoning_content")
        if (not isinstance(reasoning, str) or not reasoning.strip()
                or "<think>" in final or "</think>" in final):
            raise SuiteError("reasoning was missing or mixed into the final answer")
    # A server can emit reasoning fields even when thinking was not requested.
    for choice in response.get("choices") or []:
        message = choice.get("message") if isinstance(choice, dict) else None
        if isinstance(message, dict):
            message.pop("reasoning", None)
            message.pop("reasoning_content", None)
    return response


def _valid_prefill_sizes(sizes):
    return (isinstance(sizes, list) and bool(sizes)
            and all(type(size) is int and size > 0 for size in sizes)
            and sizes == sorted(set(sizes)))


def _graph_diagnostic(config):
    if config in ({"backend": "eager"}, {"backend": "inductor"}, *PAIRED_OP_CONFIGS):
        return True
    if not isinstance(config, dict) or PREFILL_SIZES not in config:
        return False
    if len(config) > 1 and not _paired_ops(config):
        return False
    return _valid_prefill_sizes(config[PREFILL_SIZES])


def _compilation_field(line, field):
    # Core's repr includes enums such as <CompilationMode.VLLM_COMPILE: 3>.
    # Tokenize the outer dict, decoding only the requested value.
    marker = re.search(r"\bcompilation_config=(?=\{)", line)
    if not marker:
        return None
    pattern = {"backend": r"""["']([\w.-]+)["']""",
               "mode": r"<CompilationMode\.([A-Z_]+): \d+>",
               "ir_enable_torch_wrap": r"(True|False)"}.get(field, r"(\[[^\[\]]*\])")
    config = line[marker.end():]
    depth = 0
    found = None
    try:
        for token in tokenize.generate_tokens(io.StringIO(config).readline):
            if token.string in ("{", "(", "["):
                depth += 1
            elif token.string in ("}", ")", "]"):
                depth -= 1
                if depth == 0:
                    return found if token.string == "}" else None
            elif depth == 1 and token.string in (f"'{field}'", f'"{field}"'):
                match = re.match(r"\s*:\s*" + pattern + r"\s*[,}]", config[token.end[1]:])
                if found is not None or not match:
                    return None
                found = match[1] if field in ("backend", "mode") else ast.literal_eval(match[1])
    except (tokenize.TokenError, TypeError, ValueError, SyntaxError, RecursionError):
        return None
    return None


def _observed_priority(text):
    """Parse Core's dataclass repr without executing logged expressions."""
    if not re.fullmatch(r"IrOpPriorityConfig\([^()]*\)", text):
        return None
    try:
        call = ast.parse(text, mode="eval").body
        orders = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
    except (SyntaxError, TypeError, ValueError, RecursionError):
        return None
    if (call.args or not orders or len(orders) != len(call.keywords)
            or any(not name or not isinstance(order, list) or not order
                   or not all(isinstance(item, str) and item for item in order)
                   for name, order in orders.items())):
        return None
    return orders


def _observed_config(log, configs):
    """Best-effort startup policy, independent of gates and per-layer kernel dispatch."""
    observed = {}
    final = "Final IR op priority after setting platform defaults: "
    priorities = [_observed_priority(line.partition(final)[2].strip())
                  for line in log.splitlines() if final in line]
    for line in configs:
        if "kernel_config=KernelConfig(ir_op_priority=" in line:
            match = re.search(r"\bkernel_config=KernelConfig\(ir_op_priority=(IrOpPriorityConfig\([^()]*\))", line)
            priorities.append(_observed_priority(match[1]) if match else None)
    if priorities and priorities[0] and all(value == priorities[0] for value in priorities):
        observed["ir_op_priority"] = priorities[0]
    for field in ("backend", "mode", "custom_ops", "ir_enable_torch_wrap"):
        values = [_compilation_field(line, field) for line in configs]
        if not values or values[0] is None or any(value != values[0] for value in values):
            continue
        if field == "custom_ops" and not all(isinstance(op, str) and op for op in values[0]):
            continue
        observed["compilation_" + field if field in ("backend", "mode") else field] = values[0]
    return observed


def _vllm_c_priorities(line, operators):
    # Core appends the platform fallback after the requested implementation.
    policy = re.findall(r"\bkernel_config=KernelConfig\(ir_op_priority=IrOpPriorityConfig\(([^()]*)\)", line)
    if len(policy) != 1:
        raise SuiteError("missing engine IR op priority")
    result = {}
    for op in operators:
        entries = re.findall(rf"(?:^|,\s*){op}=(\[[^\]]*\])(?=,|$)", policy[0])
        if len(entries) != 1:
            raise SuiteError(f"missing engine priority for {op}")
        try:
            order = ast.literal_eval(entries[0])
        except (ValueError, SyntaxError) as exc:
            raise SuiteError(f"invalid engine priority for {op}") from exc
        if order not in (["vllm_c"], ["vllm_c", "native"]):
            raise SuiteError(f"engine did not prioritize vllm_c for {op}")
        result[op] = order
    return result


def _mtp_attention_evidence(log, expected):
    """Match both layer tables in one process. TP1 may run inside EngineCore."""
    table = re.compile(
        r"^\(((?:Worker\S*|EngineCore) pid=\d+)\)[^\r\n]*?\battention[ \t]*\|[ \t]*[1-9]\d*[ \t]*\|"
        r"[ \t]*(\w+)(?:[ \t]+\[kv_cache=\w+\])?[ \t]*\|([^\r\n|]+)\r?$", re.MULTILINE,
    )
    layer = re.compile(r"(language_model\.)?model\.layers\.(?:\d+|\[[^\]]+\])\.self_attn\.attn")
    workers = {}
    for worker, backend, paths in table.findall(re.sub(r"\x1b\[[0-9;]*m", "", log)):
        # Core groups visual and language layers when they share a backend.
        for path in paths.split(","):
            match = layer.fullmatch(path.strip())
            if not match:
                continue
            role = "target" if match[1] else "draft"
            if backend != expected:
                raise SuiteError(f"MTP attention {role} expected {expected}, observed {backend}")
            workers.setdefault(worker, {})[role] = backend
    if not workers or any(len(rows) != 2 for rows in workers.values()):
        raise SuiteError("MTP attention requires both target and draft self-attention in the same worker")
    return next(iter(workers.values()))


def runtime_evidence(case, log, model_config):
    """Require evidence from the engine, not just echoed CLI flags."""
    evidence = {}
    if case.get("verify_mtp_attention"):
        evidence["mtp_attention"] = _mtp_attention_evidence(log, case["attention_backend"])
    expected = case.get("expected_dtype")
    kv = case.get("kv_cache_dtype", "auto")
    performance = case.get("performance_mode")
    compiler = case.get("compilation_config")
    paired = _paired_ops(compiler)
    if case.get("eager"):
        compiler = paired
    configs = [line for line in log.splitlines() if "Initializing a V1 LLM engine" in line]
    if expected or kv != "auto" or compiler or case.get("kernel_config") or performance:
        if not configs:
            raise SuiteError("missing engine configuration evidence")
        if performance:
            # VllmConfig logs this separately from the engine configuration.
            modes = re.findall(r"(?m)\bPerformance mode set to '([^'\r\n]+)'\.[ \t]*$", log)
            if set(modes) != {performance}:
                raise SuiteError("engine did not confirm performance mode")
            evidence["performance_mode"] = performance
        kernel = case.get("kernel_config")
        if kernel and kernel != RMS_KERNEL and kernel not in SINGLE_RMS_KERNELS.values():
            raise SuiteError("unsupported RMS priority diagnostic")
        operators = list(kernel["ir_op_priority"]) if kernel else []
        if paired == SILU_ROPE_CONFIG:
            operators.append("rotary_embedding")
        if operators:
            priorities = [_vllm_c_priorities(line, operators) for line in configs]
            if any(item != priorities[0] for item in priorities):
                raise SuiteError("inconsistent engine IR op priorities")
            evidence["ir_op_priority"] = priorities[0]
        if paired:
            ops = [_compilation_field(line, "custom_ops") for line in configs]
            requested = paired["custom_ops"]
            if any(not entry or not all(isinstance(op, str) for op in entry)
                   or any(entry.count(op) != 1 or "-" + op[1:] in entry for op in requested)
                   or entry != ops[0] for entry in ops):
                raise SuiteError("engine did not confirm " + ", ".join(requested))
            evidence["custom_ops"] = ops[0]
        if (compiler and PREFILL_SIZES in compiler) or (performance and not case.get("eager")):
            sizes = [_compilation_field(line, PREFILL_SIZES) for line in configs]
            target = (compiler or {}).get(PREFILL_SIZES, sizes[0])
            if any(not _valid_prefill_sizes(row) or row != target for row in sizes):
                raise SuiteError("engine did not confirm prefill capture sizes")
            evidence[PREFILL_SIZES] = sizes[0]
        elif compiler and not paired:
            # Ignore frontend arguments and backends from nested configs.
            pattern = re.compile(r"""\bcompilation_config=\{[^{}]*?["']backend["']\s*:\s*["']([^"']+)["']""")
            for line in configs:
                match = pattern.search(line)
                if not match or match[1] != compiler["backend"]:
                    raise SuiteError("engine did not confirm compilation backend")
            evidence["compilation_backend"] = compiler["backend"]
        for field, target in (("dtype", expected), ("kv_cache_dtype", kv)):
            if not target or target == "auto":
                continue
            prefix = r"torch\." if field == "dtype" else ""
            pattern = re.compile(r"\b" + field + "=" + prefix + re.escape(target) + r"(?=,|\s|$)")
            if not all(pattern.search(line) for line in configs):
                raise SuiteError(f"engine config did not confirm {field}={target}")
            evidence[field] = target
    if "rust" in case or "expected_weight_format" in case:
        frontend = "rust" if case.get("rust") else "python"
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
    observed = _observed_config(log, configs)
    if observed:
        evidence["observed_config"] = observed
    return evidence


def _mtp_snapshot(text, name, width):
    """The private server has one engine even when PP/TP span several cards."""
    from tools import vllm_mooncake_probe as probe

    counters = probe.metrics(text)
    probe.check_engines(counters, counters, expected_engines=1, expected_model=name, require_idle=True)
    if not all(key in counters and counters[key].is_integer() for key in probe.SPEC_COUNTERS):
        raise SuiteError("missing or invalid speculation counter")
    positions = {}
    prefix = "vllm:spec_decode_num_accepted_tokens_per_pos_total"
    for line in text.splitlines():
        if not line.startswith(prefix):
            continue
        metric, raw = line.rsplit(None, 1)
        if not metric.startswith(prefix + "{") or not metric.endswith("}"):
            raise SuiteError("missing speculation position")
        labels = probe._labels(metric[len(prefix) + 1:-1])
        pos = labels.get("position", "")
        count = float(raw)
        if (labels.get("model_name") != name or labels.get("engine") != "0"
                or not pos.isdecimal() or int(pos) in positions or not count.is_integer() or count < 0):
            raise SuiteError("invalid speculation position")
        positions[int(pos)] = int(count)
    if set(positions) != set(range(width)) or sum(positions.values()) != counters[probe.ACCEPTED]:
        raise SuiteError("missing or inconsistent MTP counters")
    return counters, [positions[i] for i in range(width)]


def mtp_evidence(case, log, before, after):
    """Check PP ranks and MTP activity during G2-G4, excluding warmup."""
    from tools import vllm_mooncake_probe as probe

    pp, width = case.get("pp", 1), case["mtp"]
    lines = [line for line in log.splitlines() if "Initializing a V1 LLM engine" in line]
    config = rf"speculative_config=SpeculativeConfig\(method='mtp',[^)]*\bnum_spec_tokens={width}\b"
    if not lines or not all(re.search(config, line) and re.search(
            rf"\bpipeline_parallel_size={pp}\b", line) for line in lines):
        raise SuiteError("engine did not select the requested PP and MTP configuration")
    # MultiprocExecutor appends active axes in order. A word boundary
    # immediately after the PP rank would drop workers such as PP1_TP0_EP0.
    worker = (r"\bWorker(?:_DP\d+)?_PP(\d+)(?:_PCP\d+)?(?:_TP\d+)?"
              r"(?:_DCP\d+)?(?:_EP\d+)?(?=\s|\)|$)")
    ranks = sorted({int(rank) for rank in re.findall(worker, log) + re.findall(r"\bPP rank (\d+)\b", log)})
    if pp > 1 and ranks != list(range(pp)):
        raise SuiteError("missing pipeline ranks")
    delta = probe.speculative_deltas(before[0], after[0], width)
    positions = [end - start for start, end in zip(before[1], after[1])]
    if not delta[probe.ACCEPTED] or min(positions) < 0 or max(positions) > delta[probe.DRAFTS]:
        raise SuiteError("missing acceptance or invalid MTP position deltas")
    return {"drafts": int(delta[probe.DRAFTS]), "draft_tokens": int(delta[probe.DRAFT_TOKENS]),
            "accepted_tokens": int(delta[probe.ACCEPTED]), "accepted_by_position": positions,
            "pp_ranks": ranks}


def check_mtp(case, server, output, base, name, *, before=None):
    from tools import vllm_mooncake_probe as probe

    deadline = time.monotonic() + 35
    while True:
        try:
            with urllib.request.urlopen(base + "/metrics", timeout=5) as response:
                metrics = response.read().decode()
            snapshot = _mtp_snapshot(metrics, name, case["mtp"])
            if before is None:
                # Wait for the warmup counters to reach the metrics endpoint.
                if not snapshot[0][probe.DRAFTS]:
                    raise SuiteError("no warmup drafts observed")
                return snapshot
            return mtp_evidence(case, (output / "server.log").read_text(errors="replace"), before, snapshot)
        except (ValueError, OSError) as exc:
            if isinstance(exc, ValueError) and not str(exc).startswith("no "):
                raise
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


def _core_graph_rows(log):
    """Only accept contiguous stats rows from a single API server."""
    server = re.compile(r"\(APIServer(?:_\d+)? pid=(\d+)\)")
    marker = "**CUDAGraph Stats:**"
    pending = active = False
    sources = set()
    rows = []
    for line in log.splitlines():
        pid = server.search(line)
        source = pid.group(1) if pid else None
        if "- Mode: " in line:
            sources.add(source)
            pending, active = True, False
        elif marker in line:
            sources.add(source)
            active, pending = pending, False
        elif active:
            # Core prefixes every line, including blank lines, with its logger.
            body = line.rsplit("] ", 1)[-1].strip()
            if body.startswith("|") and source in sources:
                rows.append(body)
            elif body:
                active = False
        if len(sources) > 1:
            # Never combine a prefill table with another server's decode.
            return []
    return rows


def graph_evidence(log, *, expected_mode="FULL_AND_PIECEWISE", previous_log=None):
    """Parse Core's runtime table. Startup flags and capture alone are insufficient."""
    capture = "Graph capturing finished in "
    captured = capture in log
    # Core can narrow the graph mode inside each worker after the API
    # process has already recorded its requested mode. Keep the worker
    # decision as evidence even when it precedes the measured interval.
    adjustments = set(re.findall(
        r"CUDAGraphMode\.([A-Z_]+) is not supported with ([\w.]+) backend "
        r"\(support: AttentionCGSupport\.NEVER\); setting cudagraph_mode=(PIECEWISE|NONE)\b",
        log,
    ))
    if previous_log is not None:
        if not previous_log or not log.startswith(previous_log):
            raise SuiteError("graph logs do not belong to the same append-only run")
        log = log[len(previous_log):]
        if capture not in previous_log or capture in log:
            raise SuiteError("graph window requires a stable, already captured service")
    log = re.sub(r"\x1b\[[0-9;]*m", "", log)
    worker_tables = log.count("HCU worker dispatch dp=")
    if worker_tables and worker_tables != log.count("**CUDAGraph Stats:**"):
        raise SuiteError("mixed or incomplete graph statistics sources")
    modes = re.findall(r"- Mode: (?:CUDAGraphMode\.)?([A-Z_]+)", log)
    counts = dict.fromkeys(("FULL", "PIECEWISE", "NONE"), 0)
    rows = re.findall(
        r"\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(-?\d+)\s*\|\s*"
        r"(?:CUDAGraphMode\.)?(FULL|PIECEWISE|NONE)\s*\|\s*(\d+)\s*\|",
        log.partition("**CUDAGraph Stats:**")[2] if worker_tables
        else "\n".join(_core_graph_rows(log)),
    )
    batches = Counter()
    for actual, padded, padding, mode, count in rows:
        if int(actual) > 0 and int(padded) == int(actual) + int(padding) and int(padding) >= 0:
            counts[mode] += int(count)
            batches[mode, int(actual), int(padded)] += int(count)
    expected = {"FULL_AND_PIECEWISE": {"FULL", "PIECEWISE"},
                "PIECEWISE": {"PIECEWISE"}, "FULL": {"FULL"}}
    if expected_mode not in expected:
        raise SuiteError("unsupported graph mode")
    used = {key for key in ("FULL", "PIECEWISE") if counts[key] > 0}
    issues = []
    if not captured:
        issues.append("no capture completion recorded")
    if set(modes) != {expected_mode}:
        logged = ", ".join(sorted(set(modes))) or "no mode"
        issues.append(f"expected {expected_mode}, logged {logged}")
    for mode in sorted(expected[expected_mode] - used):
        issues.append(f"no {mode} dispatch observed")
    for mode in sorted(used - expected[expected_mode]):
        issues.append(f"unexpected {mode} dispatch")
    result = {"captured": captured, "modes": sorted(set(modes)), "dispatches": counts}
    result["batches"] = [
        dict(mode=mode, tokens=tokens, padded=padded, count=count)
        for (mode, tokens, padded), count in sorted(batches.items()) if count
    ]
    if worker_tables:
        if sum(counts.values()) != worker_tables:
            raise SuiteError("invalid worker dispatch statistics")
        result["source"] = "worker_dispatch"
    if adjustments:
        result["worker_adjustments"] = [
            dict(requested=requested, backend=backend, resolved=resolved)
            for requested, backend, resolved in sorted(adjustments)
        ]
        # Never claim full graph coverage when the worker rejected it.
        for requested, backend, resolved in sorted(adjustments):
            if resolved != expected_mode:
                issues.append(f"{backend} changed {requested} to {resolved}")
    if issues:
        result["coverage_issues"] = issues
    result["verdict"] = "FAIL" if issues else "PASS"
    return result


def _valid_probe_receipt(row, name, prompt):
    if (not isinstance(row, dict) or not isinstance(name, str) or not name
            or row.get("model") != name or row.get("prompt") != prompt
            or not isinstance(row.get("usage"), dict)):
        return False
    usage = row["usage"]
    inputs, outputs, total = (usage.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens"))
    return (all(type(n) is int and n > 0 for n in (inputs, outputs, total))
            and inputs + outputs == total and outputs <= GRAPH_BUDGET
            and (row.get("finish_reason") == "stop"
                 or (row.get("finish_reason") == "length" and outputs == GRAPH_BUDGET)))


def exercise_graphs(base, name, *, replay_of=None, receipts=None):
    """Use short prefills below the capture limit, with changing inputs."""
    outputs = []
    budget = GRAPH_BUDGET
    if replay_of is not None:
        original = receipts.get("original") if isinstance(receipts, dict) else None
        if not all(isinstance(items, list) and len(items) == len(GRAPH_PROMPTS) for items in (original, replay_of)):
            raise SuiteError("missing original graph probe receipts")
    if receipts is not None:
        rows = receipts["original" if replay_of is None else "replay"] = []
    for i, prompt in enumerate(GRAPH_PROMPTS):
        payload = {"model": name, "prompt": prompt, "temperature": 0, "max_tokens": budget}
        if replay_of is not None:
            payload["logprobs"] = 5
        response = http_json(base, "/v1/completions", payload)
        if not isinstance(response, dict):
            raise SuiteError("expected a graph completion response")
        choices = response.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise SuiteError("expected one completion on graph probe")
        choice = choices[0]
        usage = response.get("usage")
        tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
        finish = choice.get("finish_reason")
        if (type(choice.get("index")) is not int or choice["index"] != 0
                or not isinstance(choice.get("text"), str) or not choice["text"].strip()
                or finish not in ("stop", "length")
                or type(tokens) is not int or not 1 <= tokens <= budget
                or (finish == "length" and tokens != budget)):
            raise SuiteError("incomplete completion on graph probe")
        if receipts is not None:
            # Cache-hit details can change on the second request. The three
            # token counts, served alias and termination must be identical.
            row = {"prompt": prompt, "model": response.get("model"), "finish_reason": finish,
                   "usage": {k: usage.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}}
            rows.append(row)
            if not _valid_probe_receipt(row, name, prompt):
                raise SuiteError(f"invalid graph probe receipt {i}")
            if replay_of is not None and row != original[i]:
                raise SuiteError(f"logprobs replay changed graph probe receipt {i}")
        if replay_of is None:
            outputs.append(choice["text"])
        else:
            if choice["text"] != replay_of[i]:
                raise SuiteError(f"logprobs replay did not reproduce probe {i}")
            outputs.append(_probe_scores(choice, tokens))
    return outputs


def _probe_scores(choice, count):
    """Only accept candidates for the exact text, with real token boundaries."""
    data = choice.get("logprobs")
    fields = ("tokens", "token_logprobs", "top_logprobs")
    if not isinstance(data, dict) or not all(
        isinstance(data.get(k), list) and len(data[k]) == count for k in fields
    ):
        raise SuiteError("incomplete graph probe logprobs")
    steps = [{"token": t, "logprob": p, "top_logprobs": top}
             for t, p, top in zip(*(data[k] for k in fields))]
    _check_probe_steps(steps, choice["text"], count)
    return steps


def _check_probe_steps(steps, text, count):
    """Use the same checks for the HTTP response and its saved trace."""
    if (not isinstance(steps, list) or len(steps) != count
            or not all(isinstance(step, dict) and isinstance(step.get("token"), str)
                       and step["token"] for step in steps)
            or "".join(step["token"] for step in steps) != text):
        raise SuiteError("graph probe tokens do not reconstruct the response")
    for step in steps:
        token, score, top = step["token"], step.get("logprob"), step.get("top_logprobs")
        if (not isinstance(top, dict) or len(top) != 5 or token not in top
                or not all(isinstance(t, str) for t in top)
                or not all(type(p) in (int, float) and math.isfinite(p) and p <= 0
                           for p in (score, *top.values()))
                or top[token] != max(top.values())
                or not math.isclose(top[token], score, abs_tol=1e-6)):
            raise SuiteError("invalid graph probe top-5 scores")


def _first_token_differences(left, right):
    """Offsets are zero-based token positions, never inferred from characters."""
    differences = []
    for prompt, a, b in zip(GRAPH_PROMPTS, left, right):
        for i in range(max(len(a), len(b))):
            x = a[i] if i < len(a) else None
            y = b[i] if i < len(b) else None
            if x is None or y is None or x["token"] != y["token"]:
                differences.append({"prompt": prompt, "first_diff_token": i, "eager": x, "default": y})
                break
    return differences


def _top5_diagnostics(eager, default):
    """Compare validated top-5 replays only while the generated prefixes agree."""
    if any(len(replay) != len(GRAPH_PROMPTS) or not all(replay)
           for replay in (eager, default)):
        return None
    compared = exact = changes = excluded = 0
    largest = location = None
    for prompt_index, (left, right) in enumerate(zip(eager, default)):
        excluded += max(len(left), len(right))
        for token_index, (a, b) in enumerate(zip(left, right)):
            # Older reports may contain selected tokens without the top-5 replay.
            x, y = a.get("top_logprobs"), b.get("top_logprobs")
            if not all(isinstance(top, dict) and len(top) == 5 for top in (x, y)):
                return None
            compared += 1
            excluded -= 1
            exact += a == b
            changes += x.keys() != y.keys()
            for candidate in sorted(x.keys() & y.keys()):
                delta = abs(x[candidate] - y[candidate])
                if largest is None or delta > largest:
                    largest = delta
                    if delta:
                        location = {"prompt_index": prompt_index, "token_index": token_index,
                                    "candidate": candidate}
            # The first differing choice still has the same input on both sides.
            if a["token"] != b["token"]:
                break
    return {"compared_steps": compared, "exact_steps": exact,
            "candidate_set_changes": changes, "excluded_steps": excluded,
            "max_abs_logprob_delta": largest, "max_delta_at": location}


def sampling_expectations():
    return [{"prompts": count, "completion_tokens": count * 32} for count in (8, 7, 6, 1, 8)]


def exercise_sampling(base, name):
    """Vary batch width after KV warmup and require every completion to finish."""
    evidence = []
    for turn, expected in enumerate(sampling_expectations()):
        count = expected["prompts"]
        prompts = [f"Round {turn}, row {i}. Count from 1 to 100:" for i in range(count)]
        response = http_json(base, "/v1/completions", {
            "model": name, "prompt": prompts, "temperature": 0.6, "seed": 0,
            "top_k": 20, "top_p": 0.95, "ignore_eos": True, "max_tokens": 32,
        })
        choices = response.get("choices") or []
        tokens = (response.get("usage") or {}).get("completion_tokens")
        if (len(choices) != count or tokens != expected["completion_tokens"]
                or any(not isinstance(c, dict) or type(c.get("index")) is not int
                       or c.get("finish_reason") != "length"
                       or not isinstance(c.get("text"), str) or not c["text"].strip()
                       for c in choices)
                or {c["index"] for c in choices} != set(range(count))):
            raise SuiteError(f"incomplete sampling response for {count} prompts")
        evidence.append({"prompts": count, "completion_tokens": tokens})
    return evidence


def _pcp_restriction(log, command):
    """Explain Core's PCP override without changing the required graph modes."""
    flag = "--prefill-context-parallel-size"
    if not isinstance(command, (list, tuple)) or command.count(flag) != 1:
        return None
    index = command.index(flag) + 1
    if index >= len(command) or not re.fullmatch(r"[1-9]\d*", str(command[index])) or int(command[index]) < 2:
        return None
    reason = ("Prefill context parallel (PCP) is enabled, which is incompatible with full CUDA graphs. "
              "Overriding cudagraph_mode to PIECEWISE.")
    clean = re.sub(r"\x1b\[[0-9;]*m", "", log)
    server = r"\(APIServer(?:_\d+)? pid=(\d+)\) "
    # Rust emits the decision from MainProcess and the dispatch table from
    # the worker extension. These are different processes by design.
    worker_stats = "tools.vllm_graph_worker.GraphDispatchWorker" in command
    logger = r"\(MainProcess pid=(\d+)\) " if worker_stats else server
    warnings = set(re.findall(
        rf"^(?:{logger})?WARNING .*\[rocm\.py:\d+\] {re.escape(reason)}\s*$", clean, re.MULTILINE))
    tables = set(re.findall(rf"^{server}.*\*\*CUDAGraph Stats:\*\*", clean, re.MULTILINE))
    if worker_stats and (tables or "HCU worker dispatch " not in clean):
        return None
    if len(warnings) != 1 or (tables and warnings != tables):
        return None
    # Check the same immutable snapshot with Core's narrower expectation.
    piecewise = graph_evidence(log, expected_mode="PIECEWISE")
    return {"pcp": int(command[index]), "source": "rocm.py", "reason": reason,
            "resolved": "PIECEWISE", "verdict": piecewise["verdict"]}


def _probe_snapshot(log_file, *, worker_dispatch):
    """Drain Core's periodic Python table. Rust reports each batch immediately."""
    if not worker_dispatch:
        interval = float(os.environ.get("VLLM_LOG_STATS_INTERVAL", "10"))
        if interval <= 0:
            interval = 10
        if not math.isfinite(interval):
            raise SuiteError("nonfinite log interval")
        time.sleep(interval + 1)
    return log_file.read_bytes()


def probe_graph_window(before, after):
    """Keep only batches logged between the original probes' two snapshots."""
    if not before or not after.startswith(before):
        raise SuiteError("probe window requires an append-only server log")
    evidence = graph_evidence(after.decode(errors="replace"),
                              previous_log=before.decode(errors="replace"))
    # Keep the replay receipt independent of human-readable diagnostics.
    evidence.pop("coverage_issues", None)
    evidence.update(start_byte=len(before), end_byte=len(after),
                    sha256=hashlib.sha256(after[len(before):]).hexdigest())
    return evidence


def recheck_probe_window(log, window):
    """Reconstruct a saved measurement without counting later logprob replays."""
    if not isinstance(window, dict):
        raise SuiteError("missing probe graph window")
    start, end = window.get("start_byte"), window.get("end_byte")
    if (type(start) is not int or type(end) is not int or not 0 < start < end <= len(log)
            or probe_graph_window(log[:start], log[:end]) != window):
        raise SuiteError("probe graph window differs from the server log")
    return window


def wait_graph_metrics(log_file, process, timeout=30):
    deadline = time.monotonic() + timeout
    while True:
        log = log_file.read_text(errors="replace")
        evidence = graph_evidence(log)
        if (evidence["verdict"] == "PASS" or time.monotonic() >= deadline
                or process.poll() is not None):
            restriction = _pcp_restriction(log, getattr(process, "args", None))
            if restriction:
                evidence["pcp_restriction"] = restriction
            return evidence
        time.sleep(1)


def tool_start_id(path, marker):
    """Read local token metadata without importing checkpoint code."""
    fast = path / "tokenizer.json"
    if fast.is_file():
        tokenizer = json.loads(fast.read_text(encoding="utf-8"))
        ids = [t.get("id") for t in tokenizer.get("added_tokens", [])
               if isinstance(t, dict) and t.get("content") == marker]
    else:
        # Some tiktoken checkpoints publish only tokenizer_config.json.
        config = json.loads((path / "tokenizer_config.json").read_text(encoding="utf-8"))
        decoder = config.get("added_tokens_decoder")
        if not isinstance(decoder, dict):
            raise SuiteError("expected an added_tokens_decoder mapping")
        ids = [int(k) if re.fullmatch(r"0|[1-9][0-9]*", k) else None
               for k, t in decoder.items() if isinstance(t, dict) and t.get("content") == marker]
    if len(ids) != 1 or type(ids[0]) is not int or ids[0] < 0:
        raise SuiteError("expected a unique tool start token in the installed checkpoint")
    return ids[0]


def exercise_tools(config, path, port, name):
    """Require both transports to produce one call with the checkpoint's own marker."""
    from tools.vllm_tool_probe import run_probe

    token_id = tool_start_id(path, config["start_token"])
    options = [str(port), name, "--compute-order", "--require-reasoning-usage",
               "--tool-start-token-id", str(token_id)]
    for key in ("temperature", "top_p", "top_k", "presence_penalty", "seed", "max_tokens"):
        options.extend(["--" + key.replace("_", "-"), str(config[key])])
    evidence = {}
    for mode, args in (("normal", []), ("stream", ["--stream"])):
        try:
            evidence[mode] = run_probe(options + args)
        except (OSError, ValueError) as exc:
            evidence[mode] = {"tool_ok": False, "error": type(exc).__name__}
    return evidence


def _paired_gates(first, second):
    left, right = first["gates"], second["gates"]
    gates = {key: "PASS" if left.get(key) == right.get(key) == "PASS" else "FAIL"
             for key in (*GATES, "MTP", "sampling", "tools", "probe-logprobs",
                         "prefix-cache", "prefix-extension")
             if key in GATES or key in left or key in right}
    if _placement(first) != _placement(second):
        gates["G1-launch"] = "FAIL"
    return gates


def _placement(run):
    return {key: run[key] for key in ("devices", "architectures", "requested_kv_cache_dtype",
                                      "kv_cache_dtype") if key in run}


def _probe_differences(eager, default):
    """Return None for incomplete evidence, [] for exact parity, or the mismatches."""
    for values in (eager, default):
        if (not isinstance(values, list) or len(values) != len(GRAPH_PROMPTS)
                or not all(isinstance(text, str) and text.strip() for text in values)):
            return None
    differences = []
    for prompt, left, right in zip(GRAPH_PROMPTS, eager, default):
        if left != right:
            offset = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b),
                          min(len(left), len(right)))
            differences.append({"prompt": prompt, "first_diff_char": offset,
                                "eager": left, "default": right})
    return differences


def _probe_inputs(run):
    """Bind both receipts to this launch, comparing only the inputs across launches."""
    receipts = run.get("probe_receipts")
    texts, scores = run.get("graph_probes"), run.get("probe_logprobs")
    if not isinstance(receipts, dict) or not all(
        isinstance(items, list) and len(items) == len(GRAPH_PROMPTS) for items in (texts, scores)
    ):
        return None
    for key in ("original", "replay"):
        rows = receipts.get(key)
        if (not isinstance(rows, list) or len(rows) != len(GRAPH_PROMPTS)
                or not all(_valid_probe_receipt(row, run.get("served_model_name"), prompt)
                           for row, prompt in zip(rows, GRAPH_PROMPTS))):
            return None
    if receipts["original"] != receipts["replay"]:
        return None
    try:
        for row, text, steps in zip(receipts["replay"], texts, scores):
            _check_probe_steps(steps, text, row["usage"]["completion_tokens"])
    except SuiteError:
        return None
    return [(row["prompt"], row["usage"]["prompt_tokens"]) for row in receipts["original"]]


def compare_graphs(eager, default):
    """Check graph coverage and deterministic probe parity for the same model."""
    gates = _paired_gates(eager, default)
    same_config = bool(eager.get("model_config_sha256")) and (
        eager["model_config_sha256"] == default.get("model_config_sha256"))
    differences = _probe_differences(eager.get("graph_probes"), default.get("graph_probes"))
    parity = differences == []
    evidence = default.get("graphs", {})
    matched = {}
    for gate in GATES[1:]:
        pair = [r.get("responses", {}).get(gate, {}) for r in (eager, default)]
        tokens = [r.get("usage", {}).get("prompt_tokens") for r in pair]
        if not (type(tokens[0]) is int and tokens[0] > 0 and tokens[0] == tokens[1]):
            gates[gate] = "FAIL"
        matched[gate] = bool(pair[0].get("choices")) and pair[0]["choices"] == pair[1].get("choices")
    gates["G5-graph"] = "PASS" if (same_config and parity and evidence.get("verdict") == "PASS") else "FAIL"
    report = {"gates": gates, "graphs": evidence,
              "same_model_config": same_config, "probe_parity": parity,
              "probe_differences": differences, "identical_choices": matched}
    # Legacy pairs have no receipts. Never combine an unbound arm with a new one.
    if gates.get("probe-logprobs") == "PASS" and any("probe_receipts" in run for run in (eager, default)):
        inputs = _probe_inputs(eager)
        report["same_probe_inputs"] = inputs is not None and inputs == _probe_inputs(default)
        if not report["same_probe_inputs"]:
            gates["probe-logprobs"] = "FAIL"
    if gates.get("probe-logprobs") == "PASS":
        report["token_differences"] = _first_token_differences(
            eager["probe_logprobs"], default["probe_logprobs"])
        if report["token_differences"]:
            gates["G5-graph"] = "FAIL"
        if same_config and _placement(eager) == _placement(default):
            diagnostics = _top5_diagnostics(eager["probe_logprobs"], default["probe_logprobs"])
            if diagnostics is not None:
                report["top5_diagnostics"] = diagnostics
    ok = eager["verdict"] == default["verdict"] == "PASS" and set(gates.values()) == {"PASS"}
    report["verdict"] = "PASS" if ok else "FAIL"
    return report


def _declares_fp8(config):
    for section in (config, config.get("text_config") or {}):
        quant = section.get("quantization_config") or {}
        if str(quant.get("quant_method")).lower() in {"fp8", "modelopt_fp8", "fbgemm_fp8"}:
            return True
        for group in (quant.get("config_groups") or {}).values():
            weights = group.get("weights") or {}
            if weights.get("type") == "float" and weights.get("num_bits") == 8:
                return True

    return False


def _tensor_dtypes(path):
    """Read shard headers without allocating weights or initializing a device."""
    from safetensors import SafetensorError, safe_open
    for shard in sorted(path.glob("*.safetensors")):
        try:
            with safe_open(shard, framework="np") as tensors:
                for key in tensors.keys():
                    yield key, tensors.get_slice(key).get_dtype()
        except SafetensorError as exc:
            raise SuiteError(f"cannot inspect checkpoint shard {shard}: {exc}") from exc


def expert_weight_format(config, seen):
    """Distinguish expert storage from compute dtype and unquantized MTP layers."""
    quant = config.get("quantization_config") or (config.get("text_config") or {}).get("quantization_config") or {}
    method = quant.get("quant_method")
    if seen == {"BF16"} and not method:
        return "bf16"
    if any(dtype.startswith("F8") for dtype in seen) and all(
            dtype == "BF16" or dtype.startswith("F8") for dtype in seen):
        return "fp8"
    if method == "slimquant_w4a8" and seen - {"BF16"} == {"I8"}:
        return "slimquant"
    if method == "compressed-tensors" and seen - {"BF16"} == {"packed:I32"}:
        for group in (quant.get("config_groups") or {}).values():
            weights = group.get("weights") or {}
            inputs = group.get("input_activations") or {}
            if (weights.get("type") == inputs.get("type") == "int"
                    and weights.get("num_bits") == 4 and inputs.get("num_bits") == 8):
                return "w4a8"
    raise SuiteError(f"unverified expert storage: {method}, {sorted(seen)}")


def _check_w8a8(config, tensors):
    """Verify channel INT8 Linear checkpoints, including dense models without experts."""
    def int8(spec, strategy, dynamic):
        return (isinstance(spec, dict) and spec.get("type") == "int" and spec.get("num_bits") == 8
                and spec.get("strategy") == strategy and spec.get("dynamic") is dynamic
                and spec.get("symmetric") is True)

    nested = (config.get("text_config") or {}).get("quantization_config")
    quant = config.get("quantization_config") or nested
    groups = quant.get("config_groups") if isinstance(quant, dict) else None
    group = next(iter(groups.values())) if isinstance(groups, dict) and len(groups) == 1 else None
    # Mixed W4A8 models can also have channel INT8 attention projections.
    if (not isinstance(group, dict) or (nested and nested != quant)
            or quant.get("quant_method") != "compressed-tensors"
            or quant.get("format") != "int-quantized" or group.get("format") != "int-quantized"
            or quant.get("quantization_status") != "compressed"
            or group.get("targets") != ["Linear"]
            or not int8(group.get("weights"), "channel", False)
            or not int8(group.get("input_activations"), "token", True)):
        raise SuiteError("expected w8a8 compressed-tensors channel weights and dynamic token activations")

    # Some channel checkpoints retain individual BF16 projections. Require
    # exact module names and cross-check them with the headers of every shard.
    ignore = quant.get("ignore")
    if (not isinstance(ignore, list) or "lm_head" not in ignore
            or not all(isinstance(module, str) for module in ignore) or len(set(ignore)) != len(ignore)):
        raise SuiteError("expected unique w8a8 exclusions including lm_head")
    excluded = {module + ".weight" for module in ignore if module != "lm_head"}
    weights, scales, retained = set(), set(), set()
    for name, dtype in tensors:
        if name.endswith(".weight") and dtype == "I8":
            weights.add(name)
        elif name.endswith(".weight_scale") and dtype == "BF16":
            scales.add(name.removesuffix("_scale"))
        elif name.endswith("_proj.weight") and dtype == "BF16":
            retained.add(name)
        elif (dtype not in ("BF16", "F32", "F16")
              or name.endswith((".weight_packed", ".weight_scale", "_proj.weight"))):
            raise SuiteError(f"unexpected w8a8 tensor {name}: {dtype}")
    if retained != excluded or retained & weights:
        raise SuiteError("w8a8 exclusions must match the retained BF16 projection weights")
    if not weights or weights != scales or "lm_head.weight" in weights:
        raise SuiteError("expected w8a8 I8 Linear weights paired with BF16 weight_scale tensors")


def dense_bf16_weight_count(config, tensors):
    """Validate dense projections independently of the compute and KV dtypes."""
    sections = (config, config.get("text_config") or {})
    if any(section.get("quantization_config") for section in sections):
        raise SuiteError("expected unquantized weights")
    if any(section.get(key) for section in sections
           for key in ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts")):
        raise SuiteError("missing expert weights in declared MoE checkpoint")
    count = 0
    projection = False
    for name, dtype in tensors:
        if (dtype.startswith("F8") or ".experts." in name
                or name.endswith((".weight_packed", ".qweight", ".qzeros", ".weight_scale"))):
            raise SuiteError(f"unexpected dense BF16 tensor: {name}")
        if name.endswith(".weight"):
            if dtype != "BF16":
                raise SuiteError(f"expected BF16 weights, found {dtype}")
            count += 1
            projection |= name.endswith(("_proj.weight", ".query_key_value.weight",
                                         ".dense_h_to_4h.weight", ".dense_4h_to_h.weight"))
    if not projection:
        raise SuiteError("no dense BF16 projection weights found")
    return count


def has_fp8_weights(path, *, expected=None):
    """Use both the quantization declaration and the actual stored dtypes."""
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if expected == "w8a8":
        _check_w8a8(config, _tensor_dtypes(path))
        return False
    fp8 = _declares_fp8(config)
    if expected is None:
        return fp8 or any(dtype.startswith("F8") for _, dtype in _tensor_dtypes(path))
    seen = set()
    tensors = _tensor_dtypes(path)
    if expected == "bf16":
        # Keep only header metadata, so each shard is opened once.
        tensors = list(tensors)
    for name, dtype in tensors:
        fp8 |= dtype.startswith("F8")
        if ".experts." in name and name.endswith((".weight", ".weight_packed", ".down_proj", ".gate_up_proj")):
            seen.add("packed:" + dtype if name.endswith(".weight_packed") else dtype)
    if expected == "bf16" and not seen and not fp8:
        dense_bf16_weight_count(config, tensors)
        return False
    actual = expert_weight_format(config, seen)
    if actual != expected or fp8 != (expected == "fp8"):
        raise SuiteError(f"expected {expected} weights, found {actual}, FP8 present={fp8}")
    return fp8


def _device_arches(env):
    # Match the serving process's device remapping and check every rank.
    probe = subprocess.run(
        [sys.executable, "-c",
         "import json, torch; print(json.dumps([torch.cuda.get_device_properties(i)"
         ".gcnArchName.split(':')[0] for i in range(torch.cuda.device_count())]))"],
        env={**os.environ, **env}, capture_output=True, text=True, timeout=120,
    )
    if probe.returncode or not probe.stdout.strip():
        raise SuiteError(f"cannot verify HCU placement: {probe.stderr[-500:]}")
    arches = json.loads(probe.stdout.splitlines()[-1])
    if not isinstance(arches, list) or not all(isinstance(arch, str) for arch in arches):
        raise SuiteError("invalid HCU device report")
    return arches


def resolve_fp8_kv(case, arches, workers):
    """Resolve generic FP8 before building the CLI and checking the engine log."""
    try:
        from hcu_adapter.bridges.vllm_capabilities import FP8_KV_DTYPE
    except ImportError as exc:
        raise SuiteError("install the paired HCU Adapter to resolve FP8 KV") from exc

    if len(arches) != workers or len(set(arches)) != 1 or arches[0] not in FP8_KV_DTYPE:
        raise SuiteError(f"expected {workers} matching HCU devices for FP8 KV, found {arches}")
    dtype = FP8_KV_DTYPE[arches[0]]
    requested = case["kv_cache_dtype"]
    if requested not in ("fp8", dtype):
        raise SuiteError(f"{arches[0]} requires {dtype} KV, requested {requested}")
    if dtype == "fp8_e5m2" and case.get("attention_backend") == "FLASHMLA_SPARSE":
        raise SuiteError("packed sparse MLA does not encode E5M2")
    return dict(case, kv_cache_dtype=dtype)


def check_placement(path, env, workers, *, expected=None, arches=None):
    if not has_fp8_weights(path, expected=expected):
        return False
    if arches is None:
        arches = _device_arches(env)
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
        result["devices"] = devices[:workers]
        port = free_port() if port is None else port
        require_free_port(port)
        name = "ci-" + case["id"] + "-" + uuid.uuid4().hex
        visibility = ",".join(map(str, devices[:workers]))
        env = {"HIP_VISIBLE_DEVICES": visibility, "CUDA_VISIBLE_DEVICES": visibility,
               "VLLM_ENGINE_READY_TIMEOUT_S": str(startup_timeout), "HF_HUB_OFFLINE": "1"}
        arches = None
        if case.get("kv_cache_dtype") in ("fp8", "fp8_e4m3", "fp8_e5m2"):
            arches = _device_arches(env)
            result.update(architectures=arches, requested_kv_cache_dtype=case["kv_cache_dtype"])
            case = resolve_fp8_kv(case, arches, workers)
            result["kv_cache_dtype"] = case["kv_cache_dtype"]
        command = _command_builder(case, path, port, name)
        if list(command[:2]) == ["vllm", "serve"]:
            result["executable"] = serve_entrypoint()
            result["python"] = sys.executable
        result.update(tp=case["tp"], enable_expert_parallel=case.get("enable_expert_parallel", False))
        result.update(command=command, model_path=str(path), served_model_name=name,
                      model_config_sha256=hashlib.sha256((path/"config.json").read_bytes()).hexdigest())
        if list(command[:2]) == ["vllm", "serve"]:
            expected = case.get("expected_weight_format")
            result["fp8_weights"] = check_placement(path, env, workers, expected=expected, arches=arches)
            if expected:
                result["weight_format"] = expected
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
                startup_log = (output/"server.log").read_text(errors="replace")
                result["startup"] = startup_metrics(startup_log, case.get("weight_loading", "default"), ready)
            verify = ("rust" in case or "expected_weight_format" in case or case.get("expected_dtype")
                      or case.get("kv_cache_dtype", "auto") != "auto"
                      or any(case.get(k) for k in ("numa_bind", "extensible_kv", "awq", "compilation_config",
                                                   "kernel_config", "performance_mode")))
            model_config = json.loads((path/"config.json").read_text(encoding="utf-8")) if verify else {}
            runtime = runtime_evidence(case, startup_log, model_config)
            if runtime:
                result["runtime"] = runtime
            if case.get("max_model_len") == -1:
                result["context_length"] = auto_fit_evidence(
                    http_json(base, "/v1/models"), name, (output/"server.log").read_text(errors="replace"))
            result["gates"]["G1-launch"] = "PASS"
            # Warmup is not counted as validation.
            chat_options = {
                "thinking": bool(case.get("reasoning_parser")),
                "max_tokens": case.get("chat_max_tokens", DEFAULT_CHAT_MAX_TOKENS),
            }
            if case.get("model_sampling"):
                chat_options["model_sampling"] = True
            result["chat_options"] = chat_options
            completion_text(chat(base, name, "Say hello in one short sentence.", **chat_options))
            if case.get("mtp"):
                result["gates"]["MTP"] = "FAIL"
                before_mtp = check_mtp(case, server, output, base, name)
            requests = [
                ("G2-generation", "Write one short sentence about the ocean.", lambda r: len(completion_text(r)) >= 4),
                ("G3-precision", "What is 2 + 2? Answer with the number only.", arithmetic_answer_ok),
                ("G4-long", "The secret passphrase is BLUEBIRD42.\n" +
                 ("Paris is the capital of France. The Seine divides the city into the Left Bank and the Right Bank.\n" * 180) +
                 "What is the secret passphrase? Reply with the passphrase only.", long_answer_ok),
            ]
            result["responses"] = {}
            for gate, prompt, judge in requests:
                try:
                    response = chat(base, name, prompt, **chat_options)
                    result["responses"][gate] = response
                    result["gates"][gate] = "PASS" if judge(response) else "FAIL"
                except (OSError, ValueError, TypeError) as exc:
                    result.setdefault("errors", {})[gate] = str(exc)
            if case.get("mtp"):
                result["speculation"] = check_mtp(case, server, output, base, name, before=before_mtp)
                result["gates"]["MTP"] = "PASS"
            if case.get("verify_sampling"):
                result["gates"]["sampling"] = "FAIL"
                result["sampling"] = exercise_sampling(base, name)
                result["gates"]["sampling"] = "PASS"
            if case.get("verify_graphs"):
                receipts = None
                if case.get("probe_logprobs"):
                    result["gates"]["probe-logprobs"] = "FAIL"
                    receipts = result["probe_receipts"] = {}
                window = receipts is not None and not case.get("eager")
                if window:
                    worker_dispatch = "--worker-extension-cls" in command
                    before_probes = _probe_snapshot(output/"server.log", worker_dispatch=worker_dispatch)
                result["graph_probes"] = exercise_graphs(base, name, receipts=receipts)
                if not case.get("eager"):
                    result["graphs"] = wait_graph_metrics(output/"server.log", server.process)
                    result["gates"]["G5-graph"] = result["graphs"]["verdict"]
                if window:
                    after_probes = _probe_snapshot(output/"server.log", worker_dispatch=worker_dispatch)
                    result["probe_graph_window"] = probe_graph_window(before_probes, after_probes)
                # Freeze the original G5 window before asking for any diagnostics.
                if receipts is not None:
                    result["probe_logprobs"] = exercise_graphs(
                        base, name, replay_of=result["graph_probes"], receipts=receipts)
                    result["gates"]["probe-logprobs"] = "PASS"
            if "tool_probe" in case:
                result["gates"]["tools"] = "FAIL"
                result["tool_probe"] = case["tool_probe"]
                evidence = exercise_tools(case["tool_probe"], path, port, name)
                result["tools"] = evidence
                if all(evidence[key]["tool_ok"] is True for key in ("normal", "stream")):
                    result["gates"]["tools"] = "PASS"
            if case.get("verify_prefix_cache"):
                from tools import vllm_prefix_probe

                result["gates"]["prefix-cache"] = "FAIL"
                result["prefix_cache"] = vllm_prefix_probe.run(name, port)
                result["gates"]["prefix-cache"] = result["prefix_cache"]["verdict"]
                if case.get("enable_mamba_shared_prefix_checkpoint"):
                    result["gates"]["prefix-extension"] = "FAIL"
                    result["prefix_extension"] = vllm_prefix_probe.run(name, port, extend_prompt=True)
                    result["gates"]["prefix-extension"] = result["prefix_extension"]["verdict"]
            if observe:
                from tools import vllm_observation

                result["custom_ops"] = os.environ.get("VLLM_HCU_USE_CUSTOM_OPS")

                def ask(prompt):
                    response = chat(base, name, prompt, **chat_options)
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
                previous = json.loads((baseline / case["id"] / "result.json").read_text(encoding="utf-8"))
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
    if not isinstance(data["models"], list) or not all(isinstance(m, dict) for m in data["models"]):
        raise SuiteError("invalid model entries")
    defaults = data.get("defaults", {})
    if not isinstance(defaults, dict) or {"id", "path"} & defaults.keys():
        raise SuiteError("manifest defaults cannot supply checkpoint identity")
    data["models"] = [{**defaults, **model} for model in data["models"]]
    ids = set()
    for model in data["models"]:
        if {"hf_overrides", "compilation_config", "kernel_config", "performance_mode", "probe_logprobs"} & model.keys():
            raise SuiteError("graph diagnostics must be requested explicitly on the command line")
        mid, path, tp = model.get("id", ""), model.get("path", ""), model.get("tp")
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", mid) or mid in ids:
            raise SuiteError("invalid or duplicate model id")
        parts = Path(path)
        if not path or parts.is_absolute() or ".." in parts.parts or "\\" in path or type(tp) is not int or not 1 <= tp <= 8:
            raise SuiteError(f"invalid local checkpoint or TP: {mid}")
        length = model.get("max_model_len", 8192)
        if type(length) is not int or (length < 1 and length != -1):
            raise SuiteError(f"invalid context length: {mid}")
        for option in ("max_num_seqs", "prefix_match_unit"):
            if option in model and (type(model[option]) is not int or model[option] < 1):
                raise SuiteError(f"invalid {option}: {mid}")
        if model.get("verify_sampling") and "max_num_seqs" in model:
            raise SuiteError(f"sampling probe requires default concurrency: {mid}")
        if "chat_max_tokens" in model:
            limit = model["chat_max_tokens"]
            if type(limit) is not int or limit < 1 or (length != -1 and limit >= length):
                raise SuiteError(f"invalid chat_max_tokens: {mid}")
        if "tool_probe" in model:
            probe = model["tool_probe"]
            if (not isinstance(probe, dict) or not model.get("reasoning_parser")
                    or not all(isinstance(probe.get(k), str) and probe[k].strip()
                               for k in ("parser", "start_token"))
                    or not re.fullmatch(r"[a-z0-9_]+", probe["parser"])
                    or not all(type(probe.get(k)) is int for k in ("top_k", "seed", "max_tokens"))
                    or not all(type(probe.get(k)) in (int, float)
                               for k in ("temperature", "top_p", "presence_penalty"))
                    or not 0 <= probe["temperature"] < float("inf") or not 0 < probe["top_p"] <= 1
                    or not -2 <= probe["presence_penalty"] <= 2 or probe["top_k"] < -1
                    or probe["max_tokens"] < 1 or (length != -1 and probe["max_tokens"] >= length)):
                raise SuiteError(f"invalid tool_probe: {mid}")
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
                     "verify_mtp_attention", "enable_mamba_shared_prefix_checkpoint", "verify_prefix_cache",
                     "verify_sampling", "model_sampling", "python_text_only", "no_async_scheduling", "explicit_only"):
            if flag in model and type(model[flag]) is not bool:
                raise SuiteError(f"invalid {flag} flag: {mid}")
        for key, choices in (
            ("expected_weight_format", ("bf16", "fp8", "w4a8", "w8a8", "slimquant")),
            ("attention_backend", ("FLASH_ATTN", "FLASHMLA", "FLASHMLA_SPARSE",
                                   "TRITON_ATTN", "TRITON_MLA")),
            ("moe_backend", ("auto", "aiter", "triton", "deep_gemm")),
            ("linear_backend", ("auto", "boltops")),
            ("reasoning_parser", ("glm45", "glm47", "qwen3", "qwen4", "deepseek_r1")),
            ("weight_loading", WEIGHT_LOADING),
            ("kv_cache_dtype", ("auto", "fp8", "fp8_e4m3", "fp8_e5m2", "fp8_ds_mla")),
        ):
            if key in model and model[key] not in choices:
                raise SuiteError(f"invalid {key}: {mid}")
        if model.get("verify_mtp_attention") and (
            "mtp" not in model
            or model.get("attention_backend") not in ("FLASH_ATTN", "TRITON_ATTN")
        ):
            raise SuiteError(f"verify_mtp_attention requires MTP and an explicit dense backend: {mid}")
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


def select_models(cases, requested):
    """Keep format-specific diagnostics addressable without mixing them into a sweep."""
    ids = requested or [case["id"] for case in cases if not case.get("explicit_only")]
    if not ids or len(ids) != len(set(ids)) or set(ids) - {case["id"] for case in cases}:
        raise SuiteError("empty selection, unknown or duplicate model ids")
    return ids


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*")
    pair = parser.add_mutually_exclusive_group()
    pair.add_argument("--compare-graphs", action="store_true",
                      help="compare eager with Core defaults and require FULL and PIECEWISE runtime dispatches")
    parser.add_argument("--probe-logprobs", action="store_true",
                        help="repeat the two graph probes after measuring G5 and record top-5 logprobs")
    pair.add_argument("--compare-frontends", action="store_true",
                        help="run the same cases sequentially with Python and Rust")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model-root", type=Path, default=Path("/public/opendas/DL_DATA/llm-models"))
    parser.add_argument("--out", type=Path, default=Path("results/vllm-l2"))
    parser.add_argument("--devices", default="0")
    parser.add_argument("--startup-timeout", type=int, default=1500)
    parser.add_argument("--no-async-scheduling", action="store_true",
                        help="repeat the same case using Core's synchronous scheduler")
    diagnostic = parser.add_mutually_exclusive_group()
    diagnostic.add_argument("--compilation-config", type=json.loads, default=argparse.SUPPRESS,
                            help="graph backend, prefill sizes, or paired +silu_and_mul with optional "
                                 "+rotary_embedding and prefill sizes")
    parser.add_argument("--kernel-config", type=json.loads, default=argparse.SUPPRESS,
                        help="paired vllm_c priority for both RMSNorm operators, or just rms_norm or "
                             "fused_add_rms_norm with --compare-graphs --probe-logprobs alone")
    parser.add_argument("--performance-mode", choices=("interactivity",),
                        help="paired --compare-graphs diagnostic using Core's own capture sizes")
    diagnostic.add_argument("--hf-overrides", type=json.loads, default=argparse.SUPPRESS,
                            help='paired --compare-graphs diagnostic, head_dtype float32 or model')
    parser.add_argument("--weight-loading", choices=WEIGHT_LOADING,
                        help="override checkpoint IO only; never changes CUDA graph mode")
    parser.add_argument("--observe", action="store_true", help="record accuracy and latency canaries")
    parser.add_argument("--baseline", type=Path, help="previous observation output directory")
    parser.add_argument("--gsm8k", type=Path, help="local main/test JSONL for --observe")
    args = parser.parse_args(argv)
    if args.probe_logprobs and not args.compare_graphs:
        parser.error("--probe-logprobs requires --compare-graphs")
    if hasattr(args, "hf_overrides"):
        from tools.vllm_numerics_worker import engine_options

        if not args.compare_graphs:
            parser.error("--hf-overrides requires --compare-graphs")
        try:
            engine_options({"hf_overrides": args.hf_overrides})
        except ValueError as exc:
            parser.error(str(exc))
    if hasattr(args, "compilation_config") and (
        not args.compare_graphs or not _graph_diagnostic(args.compilation_config)
    ):
        parser.error("--compilation-config requires --compare-graphs and one supported diagnostic")
    compiler = getattr(args, "compilation_config", None)
    paired = _paired_ops(compiler)
    silu = paired is not None
    rms = hasattr(args, "kernel_config")
    single_rms = next((label for label, config in SINGLE_RMS_KERNELS.items()
                       if rms and args.kernel_config == config), None)
    if single_rms:
        if (not args.compare_graphs or not args.probe_logprobs or hasattr(args, "hf_overrides")
                or hasattr(args, "compilation_config") or args.performance_mode
                or args.no_async_scheduling or args.weight_loading is not None):
            parser.error("single RMS priority requires --compare-graphs --probe-logprobs without other diagnostics")
    elif rms and (not args.compare_graphs or args.kernel_config != RMS_KERNEL or hasattr(args, "hf_overrides")
                  or (hasattr(args, "compilation_config") and not silu)):
        parser.error("--kernel-config requires paired vllm_c RMS priority, optionally with a paired SiLU diagnostic")
    if args.performance_mode and (not args.compare_graphs or hasattr(args, "hf_overrides")
                                  or (compiler and compiler not in PAIRED_OP_CONFIGS)):
        parser.error("--performance-mode requires --compare-graphs with only optional paired operator settings")
    if rms or silu or args.performance_mode:
        labels = ((single_rms or "rms-vllm-c", rms), ("silu", silu), ("rope", paired == SILU_ROPE_CONFIG),
                  ("prefill-sizes", silu and PREFILL_SIZES in compiler), ("interactivity", args.performance_mode))
        args.out /= "diag-" + "-".join(name for name, active in labels if active)
    if args.gsm8k and not args.observe:
        parser.error("--gsm8k requires --observe")
    if args.baseline and (not args.observe or args.baseline.resolve() == args.out.resolve()):
        parser.error("--baseline requires --observe and a separate previous output directory")
    if (args.compare_frontends or args.compare_graphs) and args.observe:
        parser.error("paired runs and baseline observation require separate output directories")
    cases = load_models(args.manifest)
    try:
        ids = select_models(cases, args.models)
    except SuiteError as exc:
        parser.error(str(exc))
    if (not re.fullmatch(r"(?:0|[1-9]\d*)(?:,(?:0|[1-9]\d*))*", args.devices)
            or len(set(args.devices.split(','))) != len(args.devices.split(','))):
        parser.error("devices must be unique explicit numeric IDs")
    devices = list(map(int, args.devices.split(',')))
    summary = {"framework": "vllm", "layer": "L2", "models": {}, "items": {}, "verdict": "FAIL"}
    summary["placements"] = {}
    summary["unselected_explicit"] = [c["id"] for c in cases if c.get("explicit_only") and c["id"] not in ids]
    try:
        summary["packages"] = {key: importlib.metadata.version(key) for key in ("vllm", "hcu-adapter", "torch")}
        try:
            summary["packages"]["hcu-vllm-das-plugin"] = importlib.metadata.version("hcu-vllm-das-plugin")
        except importlib.metadata.PackageNotFoundError:
            pass  # Adapter-only runs are supported.
        for mid in ids:
            case = next(case for case in cases if case["id"] == mid)
            if args.no_async_scheduling:
                case = dict(case, no_async_scheduling=True)
            if args.weight_loading is not None:
                case = dict(case, weight_loading=args.weight_loading)
            if args.compare_graphs:
                reference_name, graph_name = "eager", "default"
                overrides = {}
                if args.probe_logprobs:
                    overrides["probe_logprobs"] = True
                if args.performance_mode:
                    overrides["performance_mode"] = args.performance_mode
                if rms:
                    overrides["kernel_config"] = args.kernel_config
                if hasattr(args, "compilation_config"):
                    if not silu or PREFILL_SIZES in compiler:
                        graph_name = "graph-" + args.compilation_config.get("backend", "prefill-sizes")
                    overrides["compilation_config"] = args.compilation_config
                elif hasattr(args, "hf_overrides"):
                    suffix = "-head-" + args.hf_overrides["head_dtype"]
                    reference_name, graph_name = "eager" + suffix, "graph" + suffix
                    overrides["hf_overrides"] = args.hf_overrides
                summary.update(overrides)
                case = dict(case, **overrides)
                runs = [run_case(dict(case, eager=eager, verify_graphs=True), args.model_root,
                                 args.out/mid/name, devices=devices, startup_timeout=args.startup_timeout)
                        for name, eager in ((reference_name, True), (graph_name, False))]
                result = compare_graphs(*runs)
                # Changing the backend also affects Core's default IR and custom operators.
                # Retain both observed policies, even when the token comparison fails.
                policies = {name: policy for name, run in zip((reference_name, graph_name), runs)
                            if isinstance(policy := run.get("runtime", {}).get("observed_config"), dict) and policy}
                if policies:
                    summary.setdefault("graph_policies", {})[mid] = policies
                if "top5_diagnostics" in result:
                    summary.setdefault("top5_diagnostics", {})[mid] = result["top5_diagnostics"]
                summary["placements"][mid] = {reference_name: _placement(runs[0]), graph_name: _placement(runs[1])}
                result.update(overrides)
                write_json(args.out/mid/"result.json", result)
            elif args.compare_frontends:
                pair = [run_case(dict(case, rust=rust), args.model_root, args.out/mid/name,
                                 devices=devices, startup_timeout=args.startup_timeout)
                        for name, rust in (("python", False), ("rust", True))]
                result = compare_frontends(*pair)
                summary["placements"][mid] = {"python": _placement(pair[0]), "rust": _placement(pair[1])}
                write_json(args.out/mid/"result.json", result)
            else:
                result = run_case(case, args.model_root, args.out/mid, devices=devices, startup_timeout=args.startup_timeout,
                                  observe=args.observe, baseline=args.baseline, gsm8k=args.gsm8k)
                summary["placements"][mid] = _placement(result)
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
