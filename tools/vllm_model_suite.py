# SPDX-License-Identifier: Apache-2.0
"""Adapter L2: launch an owned vllm serve process and run four smoke gates."""
from __future__ import annotations

import argparse
import ast
from bisect import bisect_left
from collections import Counter
from contextlib import ExitStack
import hashlib
from importlib.machinery import PathFinder
import importlib.metadata
import importlib.util
import io
from itertools import product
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
import tempfile
import time
import tokenize
import urllib.error
import urllib.request
import uuid

from tools.hcu_ci_preflight import RELEASE_RECHECKS, require_idle
from tools.vllm_upstream_gate import write_json
from tools.vllm_gate_process import install_sigterm_handler, terminate_owned_group
from tools.vllm_output_diagnostics import truncation_status
from tools.vllm_parallel_profile import graph_output_rank, strip_log_colors, worker_dispatches
from tools.vllm_runtime_versions import check_versions

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_ROOT = Path("/public/opendas/DL_DATA/llm-models")
LOCAL_MODEL_ROOT = Path("/models")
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


class TruncatedCompletion(SuiteError):
    """A completed HTTP response exhausted the generation budget."""


def transfer_checkpoint(root):
    """Resolve the shared Preload/Mooncake fixture, never a different model."""
    root = Path(root)
    # Older PR workflows pass the flat local mount even on shared runners.
    # Keep custom roots isolated and let an incomplete checkpoint fail in place.
    mounts = (DEFAULT_MODEL_ROOT, LOCAL_MODEL_ROOT)
    roots = [root]
    if root in mounts:
        roots.extend(p for p in mounts if p != root)
    fixture = Path("qwen3/Qwen3-8B")
    for base in roots:
        for model in (base / fixture.name, base / fixture):
            # Shared mounts can have an empty placeholder beside the real
            # family directory. Keep explicit links and partial installs visible.
            if model.is_symlink():
                return model
            if model.is_dir() and next(model.iterdir(), None) is None:
                continue
            if model.exists():
                return model
    return root / fixture.name


def completion_text(response):
    try:
        choice = response["choices"][0]
        if choice["finish_reason"] == "length":
            usage = response.get("usage")
            count = usage.get("completion_tokens") if isinstance(usage, dict) else None
            if type(count) is not int or count < 0:
                count = "unknown"
            status = truncation_status(choice.get("message"))
            raise TruncatedCompletion(
                f"truncated completion (finish_reason=length, completion_tokens={count}, {status})")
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
    if "extensible_kv" in case:
        command.append("--enable-extensible-kv-cache" if case["extensible_kv"]
                       else "--no-enable-extensible-kv-cache")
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
        # Rust 0.36 ignores the switch. Python requires it for tool_choice=auto.
        if case.get("rust") is not True:
            command.append("--enable-auto-tool-choice")
        command.extend(["--tool-call-parser", case["tool_probe"]["parser"]])
    return command


def launch_matches(case, command, path, port, model_name):
    """Accept the exact current launch or the previous Rust tool-probe suffix."""
    expected = server_argv(case, path, port, model_name)
    if command == expected:
        return True
    if case.get("rust") is not True or "tool_probe" not in case:
        return False
    parser = ["--tool-call-parser", case["tool_probe"]["parser"]]
    return (expected[-2:] == parser
            and command == expected[:-2] + ["--enable-auto-tool-choice"] + parser)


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


# Core 0.36 uses this setting for both worker teardown and EngineCore grace
# after an immediate request abort. Keep the service CLI and drain policy intact.
_WORKER_TIMEOUT = "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"
_CI_WORKER_SECONDS = 90
_CI_SERVER_SECONDS = 150


def is_device_fault(line):
    """Recognize HCU runtime diagnostics, not a prompt mentioning a VMFault."""
    return bool(re.fullmatch(
        r"(?:\([^)]*pid=\d+\)\s*)?(?:>+\s*KERNEL VMFault\s*!+\s*<+"
        r"|Invalid address access: 0x[0-9a-fA-F]+, Error code: \d+\.?)", line.strip()
    ))


def _shutdown_diagnostics(path):
    # Worker failures can be hidden by a successful launcher exit.
    escalation = None
    leaked = False
    device_fault = False
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if not device_fault and ("VMFault" in line or "Invalid address access" in line):
                device_fault = is_device_fault(line)
            if not escalation:
                if "[shutdown] Subprocess manager: force killing remaining processes" in line:
                    escalation = "frontend"
                elif "[shutdown] Process manager: force killing remaining process" in line:
                    escalation = "engine"
                elif "[shutdown] Executor: workers still running after" in line:
                    escalation = "worker"
            if "nanobind: leaked" in line and re.fullmatch(
                r"(?:\([^)]*pid=\d+\)\s*)?nanobind: leaked [1-9]\d* (?:instances?|types?|functions?)!",
                line.strip(),
            ):
                leaked = True
    return escalation, leaked, device_fault


def runtime_packages():
    packages = {key: importlib.metadata.version(key) for key in ("vllm", "hcu-adapter", "torch")}
    try:
        packages["hcu-vllm-das-plugin"] = importlib.metadata.version("hcu-vllm-das-plugin")
    except importlib.metadata.PackageNotFoundError:
        pass  # Adapter-only runs are supported.
    return packages


def isolate_service_path(env: dict[str, str]) -> None:
    """Keep external library paths without putting this checkout ahead of wheels."""
    paths = env.pop("PYTHONPATH", "").split(os.pathsep)
    external = [p for p in paths if p and Path(p).resolve() != ROOT]
    if external:
        # A container may export its system site-packages ahead of a new venv.
        # Check the child's path, not the controller's already imported modules.
        if sys.prefix != sys.base_prefix:
            local = Path(sysconfig.get_path("purelib"))
            for module in ("hcu_adapter", "hcu_vllm_das", "sitecustomize"):
                expected = local / ("sitecustomize.py" if module == "sitecustomize" else f"{module}/__init__.py")
                if expected.is_file():
                    spec = PathFinder.find_spec(module, external)
                    if spec and spec.origin and Path(spec.origin).resolve() != expected.resolve():
                        raise SuiteError(f"installed {module} {expected} shadowed by {spec.origin}")
        env["PYTHONPATH"] = os.pathsep.join(external)


MODULE_SERVE = (sys.executable, "-P", "-m", "vllm.entrypoints.cli.main", "serve")


class OwnedServer:
    """Never discover/terminate processes by name or port."""
    def __init__(self, command, log_path, env, *, inherit_env=True):
        self.command, self.log_path = command, Path(log_path)
        self.env = {**os.environ, **env} if inherit_env else dict(env)
        self._serving = tuple(command[:2]) == ("vllm", "serve") or tuple(command[:5]) == MODULE_SERVE
        self.shutdown = {}
        self._observe = False
        if self._serving:
            self.env.setdefault(_WORKER_TIMEOUT, str(_CI_WORKER_SECONDS))
            # The parent pytest/CI job can carry isolation settings. Exercise
            # installed entry points exactly as a clean CLI invocation would.
            self.env.pop("HCU_ADAPTER_HOST", None)
            self.env.pop("VLLM_PLUGINS", None)
            isolate_service_path(self.env)
            if "--worker-extension-cls" in command:
                idx = command.index("--worker-extension-cls") + 1
                self._observe = list(command[idx:idx + 1]) == ["tools.vllm_graph_worker.GraphDispatchWorker"]
        self.process = None
        self.log = None
        self._resources = ExitStack()

    def __enter__(self):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.log = self._resources.enter_context(self.log_path.open("w", encoding="utf-8"))
            if self._observe:
                # Expose only the observer. Adding ROOT here shadows the installed
                # adapter and sitecustomize on every spawned worker.
                directory = self._resources.enter_context(tempfile.TemporaryDirectory(
                    prefix="graph-worker-", dir=self.log_path.parent.resolve()))
                package = Path(directory) / "tools"
                package.mkdir()
                (package / "__init__.py").touch()
                shutil.copyfile(ROOT / "tools/vllm_graph_worker.py", package / "vllm_graph_worker.py")
                paths = [directory, self.env.get("PYTHONPATH")]
                self.env["PYTHONPATH"] = os.pathsep.join(filter(None, paths))
            self.process = subprocess.Popen(self.command, env=self.env, stdout=self.log,
                                            stderr=subprocess.STDOUT, start_new_session=os.name == "posix")
        except BaseException:
            self._resources.close()
            raise
        return self

    def _stop_service(self):
        # Signal the owner first. A group-wide SIGTERM races the controller's
        # own worker shutdown and can orphan workers and the resource tracker.
        process = self.process
        started = time.monotonic()
        evidence = self.shutdown
        evidence.update(worker_timeout=self.env[_WORKER_TIMEOUT], escalation=None)
        try:
            if process.poll() is not None:
                evidence["escalation"] = "premature_exit"
                raise SuiteError("server exited before shutdown")
            process.terminate()
            process.wait(timeout=_CI_SERVER_SECONDS)
            if os.name == "posix":
                try:
                    os.killpg(process.pid, 0)
                except ProcessLookupError:
                    pass
                else:
                    evidence["escalation"] = "remaining_group"
                    raise SuiteError("server exited with a surviving process group")
        except BaseException as exc:
            if isinstance(exc, subprocess.TimeoutExpired):
                evidence["escalation"] = "controller_timeout"
            terminate_owned_group(process)
            raise
        finally:
            evidence.update(returncode=process.returncode,
                            elapsed_seconds=round(time.monotonic() - started, 3))
            # A startup crash can carry the only device-fault diagnostic.
            # Never replace a process failure with a secondary log read error.
            try:
                stage, leak, fault = _shutdown_diagnostics(self.log_path)
            except OSError as exc:
                evidence["diagnostics_error"] = str(exc)
            else:
                evidence.update(nanobind_leak=leak, device_fault=fault)
                if stage and evidence["escalation"]:
                    evidence["log_escalation"] = stage
                elif stage:
                    evidence["escalation"] = stage
        if ("diagnostics_error" in evidence or process.returncode != 0 or evidence["escalation"]
                or evidence["nanobind_leak"] or evidence["device_fault"]):
            raise SuiteError(f"server shutdown failed: {evidence}")

    def __exit__(self, exc_type, *_):
        try:
            if self.process is not None:
                # Cancellation has a short deadline. A failed request or readiness
                # check still leaves a live server that should stop its own workers.
                if not self._serving or (exc_type is not None and not issubclass(exc_type, Exception)):
                    terminate_owned_group(self.process)
                else:
                    try:
                        self._stop_service()
                    except (OSError, subprocess.SubprocessError, SuiteError) as exc:
                        if exc_type is None:
                            raise
                        self.shutdown["error"] = str(exc)
        finally:
            self._resources.close()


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
         model_sampling=False, presence_penalty=None):
    payload = {
        "model": name, "messages": [{"role": "user", "content": prompt}],
        "seed": 0, "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    # Let the server resolve the checkpoint's generation defaults on opt-in.
    if not model_sampling:
        payload["temperature"] = 0
    if presence_penalty is not None:
        payload["presence_penalty"] = presence_penalty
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


def _engine_prefill_sizes(configs, target=None):
    sizes = [_compilation_field(line, PREFILL_SIZES) for line in configs]
    if (not sizes or any(not _valid_prefill_sizes(row) or row != sizes[0] for row in sizes)
            or (target is not None and target != sizes[0])):
        raise SuiteError("engine did not confirm prefill capture sizes")
    return sizes[0]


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


def _attention_ranges(indices):
    """Read exact Core layer ranges. A lossy min-max (count) cannot prove coverage."""
    if indices.startswith("["):
        indices = indices[1:-1]
    for part in indices.split(","):
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", part.strip())
        if not match:
            raise SuiteError("expected exact attention layer indices")
        first, last = int(match[1]), int(match[2] or match[1])
        if last < first:
            raise SuiteError("reversed attention layer range")
        yield first, last


def _attention_evidence(log, expected, *, mtp, dense=False, kv="auto", dense_mla=False,
                        worker_pids=None, uniform_target_kv=False, full_attention_layers=None):
    """Check Core's language layer inventory, independent of CLI and prefill selection."""
    table = re.compile(
        r"^(?:\(((?:Worker|EngineCore)\S* pid=\d+)\)[^\r\n]*?)?[ \t]*\battention[ \t]*\|[ \t]*([1-9]\d*)[ \t]*\|"
        r"[ \t]*(\w+)(?:[ \t]+\[kv_cache=(\w+)\])?[ \t]*\|([^\r\n|]+)\r?$", re.MULTILINE,
    )
    # Core can group disjoint layer ranges (including commas) and several
    # module paths in one row. Ignore visual, GDN and sparse indexer layers.
    layer = re.compile(
        r"(?:^|,)\s*(language_model\.)?model\.layers\.(?P<indices>\d+|\[[^\]]+\])\."
        r"(?P<draft>mtp_block\.)?self_attn(?:\.attn|\.mla_attn(?:\.mla_attn)?)?(?=\s*(?:,|$))"
    )
    workers = {}
    identities = {f"{name} pid={pid}" for name, pid in (worker_pids or {}).items()}
    tagged = False
    packed = kv == "fp8_ds_mla"
    kind = "MTP" if mtp else "dense" if dense else "language"
    ranges = []
    for worker, count, backend, dtype, paths in table.findall(strip_log_colors(log)):
        if not worker and (mtp or dense):
            if (packed or dense_mla) and layer.search(paths):
                raise SuiteError(f"{kind} attention requires a worker identity for MLA")
            continue  # The existing per-worker contracts require a process identity.
        row_count = 0
        for match in layer.finditer(paths):
            # Both packed GLM and dense DeepSeek MLA put the target under
            # model.layers and the draft under mtp_block. Hybrid MTP uses
            # language_model to distinguish the target instead.
            hybrid_draft = mtp and not (packed or dense_mla) and not match[1]
            role = "draft" if match["draft"] or hybrid_draft else "target"
            if full_attention_layers is not None and role == "target":
                for first, last in _attention_ranges(match["indices"]):
                    ranges.append((first, last))
                    row_count += last - first + 1
            if worker_pids is not None and not dense_mla and worker not in identities:
                raise SuiteError(f"{kind} attention row belongs to an unexpected worker")
            if dense_mla:
                if worker not in identities:
                    raise SuiteError("DCP attention requires a worker from this engine's TP+EP groups")
                if backend not in ("FLASHMLA", "TRITON_MLA") or dtype not in ("", "bfloat16"):
                    raise SuiteError("DCP requires dense BF16 MLA on target and draft")
                if expected is None:
                    expected = backend  # Auto selection must agree across every subsequent row.
            if (dense_mla or expected) and backend != expected:
                raise SuiteError(f"{kind} attention {role} expected {expected}, observed {backend}")
            # Core omits the KV tag for auto layers, including intentional skips.
            # Only homogeneous cases opt in to checking every target row.
            require_tag = (packed or uniform_target_kv) if role == "target" else packed and mtp
            if (dtype or require_tag) and kv != "auto" and dtype != kv:
                raise SuiteError(f"{kind} attention {role} expected KV {kv}, observed {dtype or 'auto'}")
            if role == "target" and dtype:
                tagged = True
            workers.setdefault(worker, {})[role] = backend
        if row_count and row_count != int(count):
            raise SuiteError("attention count differs from the listed layer indices")
    if full_attention_layers is not None:
        # A single-device inventory must not combine partial reports from other workers.
        if len([roles for roles in workers.values() if "target" in roles]) != 1:
            raise SuiteError("expected one complete attention inventory")
        # Require an exact partition without expanding untrusted ranges.
        cursor = 0
        for first, last in sorted(ranges):
            if first != cursor:
                raise SuiteError(f"missing or overlapping attention layers at {cursor}")
            cursor = last + 1
        if cursor != full_attention_layers:
            raise SuiteError(f"expected {full_attention_layers} attention layers, observed {cursor}")
    # Core logs once globally and omits kv_cache for layers using auto.
    # An explicit KV format must still be visible on the target itself.
    if kv != "auto" and not tagged:
        raise SuiteError(f"{kind} attention requires a target layer with kv_cache={kv}")
    if not mtp:
        if not any("target" in roles for roles in workers.values()):
            raise SuiteError(f"{kind} attention requires a language self-attention row")
        return expected
    if not workers or any(len(rows) != 2 for rows in workers.values()):
        raise SuiteError("MTP attention requires both target and draft self-attention in the same worker")
    return next(iter(workers.values()))


_AITER_EXPERTS = {
    "CTTPAiterW4A8Method": "",
    "HcuAiterInt8Experts": " [w=int8, a=int8]",
    "CTChannelFp8Experts": " [w=float8_e4m3fn, a=float8_e4m3fn]",
}


def _aiter_inventory(log, config, case, served_path):
    """Core logs one global inventory per model. It proves layer selection, not kernel calls."""
    expected = case["aiter_experts"]
    try:
        fields = _mtp_engine_fields(config, 3)
    except SuiteError as exc:
        raise SuiteError("AITER experts require MTP3") from exc
    paths = [v for k, v in fields if k == "model"]
    if len(paths) != 1 or (served_path is not None and paths != [repr(str(served_path))]):
        raise SuiteError("AITER engine checkpoint differs from launch")
    for axis in ("tensor", "pipeline", "data", "decode_context"):
        size = case["tp"] if axis == "tensor" else 1
        if [v for k, v in fields if k == f"{axis}_parallel_size"] != [str(size)]:
            raise SuiteError(f"AITER engine has incorrect {axis} parallel size")
    worker_name = "Worker_TP0" if case["tp"] > 1 else "EngineCore"
    owner = role = None
    selected = {}
    for line in strip_log_colors(log).splitlines():
        header = re.search(r"Backends selected for (\w+) \((.+)\):$", line)
        if not header and not re.search(r"\bmoe\s*\|", line):
            continue
        worker = re.match(rf"^\(({worker_name} pid=[1-9]\d*)\)", line)
        if not worker or (owner is not None and owner != worker[1]):
            raise SuiteError("AITER experts require the same worker for both models")
        owner = worker[1]
        if header:
            if role is not None or repr(header[2]) != paths[0]:
                raise SuiteError("AITER experts have missing rows or mismatched model paths")
            role = "draft" if header[1].endswith("MTP") else "target"
            continue
        if role is None or role in selected:
            raise SuiteError("AITER experts have unexpected or repeated MoE rows")
        current = re.search(r"\bmoe\s*\|\s*([1-9]\d*)\s*\|\s*(\w+)([^|]*)\|\s*(.*?)\s*$", line)
        count = expected["layers"] if role == "target" else 1
        indices = "0" if count == 1 else f"0-{count-1}"
        prefix = "language_model." if role == "target" else ""
        modules = f"{prefix}model.layers.[{indices}].mlp.experts.routed_experts"
        if (not current or int(current[1]) != count or current[2] != expected[role]
                or current[3].rstrip() != _AITER_EXPERTS[expected[role]] or current[4] != modules):
            raise SuiteError(f"AITER experts mismatch for {role}")
        selected[role] = current[2]
        if role == "target":
            selected["layers"] = int(current[1])
        role = None
    if role is not None or selected != expected:
        raise SuiteError("missing AITER target or draft experts")
    return selected


def _kv_allocation_evidence(case, log):
    """Distinguish Core's static fallback from a successful VMM extension."""
    expected = case.get("expected_kv_allocation")
    if expected is None and "extensible_kv" not in case:
        return {}
    lines = strip_log_colors(log).splitlines()
    extensions = [s for s in lines if "Extended KV cache to" in s]
    reasons = [s for s in lines if "Disabling the extensible KV cache:" in s]
    if expected == "address_fallback":
        if (extensions or len(reasons) != 1 or not re.search(
                r"\(EngineCore pid=[1-9]\d*\).*?\[abstract\.py:\d+\] "
                r"Disabling the extensible KV cache: (?:HCU could not reserve [1-9]\d* virtual "
                r"bytes for the KV budget \(GPU driver error 2:|another rank cannot reserve "
                r"its HCU KV address range\.)", reasons[0])):
            raise SuiteError("missing or conflicting HCU KV address fallback")
        return {"kv_allocation": "address_fallback"}
    if case.get("extensible_kv") is False:
        if extensions or reasons:
            raise SuiteError("unexpected VMM activity with extensible KV disabled")
        return {}

    # Match every active parallel axis. DCP is a subgroup of TP and EP is
    # an additional label on the same workers, not another worker dimension.
    widths = [case.get(axis, 1) for axis in ("pp", "pcp", "tp")]
    ranks = set(product(*(range(w) for w in widths)))
    blocks, pids = {}, set()
    for line in extensions:
        m = re.search(
            r"\((EngineCore|Worker(?:_PP(\d+))?(?:_PCP(\d+))?(?:_TP(\d+))?(?:_DCP\d+)?(?:_EP\d+)?) "
            r"pid=([1-9]\d*)\).*?\[extensible_kv_cache\.py:\d+\] Extended KV cache to "
            r"([1-9]\d{0,2}(?:,\d{3})+|[1-9]\d*) blocks\b", line)
        if not m or (m[1] == "EngineCore" and len(ranks) > 1):
            raise SuiteError("invalid KV extension worker or block count")
        labels = m.group(2, 3, 4)
        if any(width > 1 and label is None for width, label in zip(widths, labels)):
            raise SuiteError("missing KV extension worker axis")
        rank = tuple(int(i or 0) for i in labels)
        if rank in blocks or m[5] in pids:
            raise SuiteError("duplicate KV extension worker")
        blocks[rank] = int(m[6].replace(",", ""))
        pids.add(m[5])
    if reasons or blocks.keys() != ranks or len(set(blocks.values())) != 1:
        raise SuiteError("missing or inconsistent KV extension after warmup")
    return {"extended_blocks": next(iter(blocks.values()))}


def _engine_fields(config):
    """Split Core's one-line repr at outer commas without evaluating logged code."""
    # Core emits the service alias unquoted. A UUID suffix such as "-0b3d"
    # looks like an invalid binary literal to Python's tokenizer. Mask only
    # plain alias characters and keep offsets for slicing the original values.
    lexical = re.sub(r"(?<=\bserved_model_name=)[\w./:-]+(?=,|$)",
                     lambda m: "x" * len(m[0]), config)
    start = depth = 0
    try:
        for token in tokenize.generate_tokens(io.StringIO(lexical + ",").readline):
            if token.string in ("(", "[", "{"):
                depth += 1
            elif token.string in (")", "]", "}"):
                depth -= 1
            elif token.string == "," and depth == 0:
                key, _, value = config[start:token.start[1]].strip().partition("=")
                yield key.strip(), value.strip()
                start = token.end[1]
    except (tokenize.TokenError, SyntaxError) as exc:
        raise SuiteError("invalid engine initialization") from exc


def _single_engine_config(log, version=None):
    engines = [line for line in log.splitlines() if "Initializing a V1 LLM engine" in line]
    if len(engines) != 1:
        raise SuiteError("expected one engine initialization per arm")
    engine = strip_log_colors(engines[0])
    header = re.search(r"Initializing a V1 LLM engine \(v([^()]+)\) with config: ", engine)
    if not header or (version is not None and header[1] != version):
        raise SuiteError("missing or inconsistent engine version")
    check_versions({"vllm": header[1]}, require_plugin=False)
    return engine[header.end():]


def paired_engine_config(log, case, path, alias, *, version=None):
    """Bind one eager/graph arm to Core's actual startup, independently of argv."""
    config = _single_engine_config(log, version)
    fields = list(_engine_fields(config))
    for key, expected in (("model", repr(str(path))), ("tensor_parallel_size", case["tp"]),
                          ("enforce_eager", case["eager"]), ("served_model_name", alias)):
        if [value for name, value in fields if name == key] != [str(expected)]:
            raise SuiteError(f"missing or inconsistent engine {key}")
    return config


def runtime_evidence(case, log, model_config, *, served_path=None, uniform_target_kv=False,
                     full_attention_layers=None):
    """Require evidence from the engine, not just echoed CLI flags."""
    evidence = {}
    expected = case.get("expected_dtype")
    kv = case.get("kv_cache_dtype", "auto")
    configs = [strip_log_colors(line) for line in log.splitlines() if "Initializing a V1 LLM engine" in line]
    owners = None
    if full_attention_layers is not None:
        # The single-device KV lane logs the table in the initializing EngineCore.
        # A complete table from another process is not evidence for this arm.
        owner = len(configs) == 1 and re.match(r"^\(EngineCore pid=([1-9]\d*)\)", configs[0])
        if not owner:
            raise SuiteError("expected one identifiable EngineCore for the attention inventory")
        owners = {"EngineCore": owner[1]}
    if case.get("attention_backend") or kv != "auto":
        mtp, dense = case.get("verify_mtp_attention"), case.get("verify_dense_attention")
        observed = _attention_evidence(log, case.get("attention_backend"), mtp=mtp, dense=dense,
                                       kv=kv, worker_pids=owners, uniform_target_kv=uniform_target_kv,
                                       full_attention_layers=full_attention_layers)
        if mtp or dense:
            evidence["mtp_attention" if mtp else "dense_attention"] = observed
    performance = case.get("performance_mode")
    compiler = case.get("compilation_config")
    paired = _paired_ops(compiler)
    if case.get("eager"):
        compiler = paired
    moe = case.get("moe_backend", "auto")
    if moe != "auto" or "aiter_experts" in case:
        try:
            config = _single_engine_config(log)
            kernels = [v for k, v in _engine_fields(config) if k == "kernel_config"]
            if (len(kernels) != 1 or not kernels[0].startswith("KernelConfig(")
                    or not kernels[0].endswith(")")):
                raise SuiteError("expected one kernel_config")
            fields = _engine_fields(kernels[0][len("KernelConfig("):-1])
            if [v for k, v in fields if k == "moe_backend"] != [repr(moe)]:
                raise SuiteError("missing or inconsistent moe_backend")
        except ValueError as exc:
            raise SuiteError(f"engine did not confirm MoE backend {moe.upper()}: {exc}") from exc
        evidence["moe_backend"] = moe
        if "aiter_experts" in case:
            evidence["aiter_experts"] = _aiter_inventory(log, config, case, served_path)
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
            evidence[PREFILL_SIZES] = _engine_prefill_sizes(configs, (compiler or {}).get(PREFILL_SIZES))
        elif compiler and not paired:
            # Ignore frontend arguments and backends from nested configs.
            pattern = re.compile(r"""\bcompilation_config=\{[^{}]*?["']backend["']\s*:\s*["']([^"']+)["']""")
            for line in configs:
                match = pattern.search(line)
                if not match or match[1] != compiler["backend"]:
                    raise SuiteError("engine did not confirm compilation backend")
            evidence["compilation_backend"] = compiler["backend"]
        precision = {k: v for k, v in (("dtype", expected), ("kv_cache_dtype", kv)) if v and v != "auto"}
        if precision:
            for line in configs:
                config = line.partition("Initializing a V1 LLM engine")[2]
                config = re.sub(r"^(?: \(v[^()]+\) with config)?:?\s*", "", config)
                fields = list(_engine_fields(config))
                for field, target in precision.items():
                    value = f"torch.{target}" if field == "dtype" else target
                    if [v for k, v in fields if k == field] != [value]:
                        raise SuiteError(f"engine config did not confirm {field}={target}")
            evidence.update(precision)
    if "rust" in case or "expected_weight_format" in case:
        frontend = "rust" if case.get("rust") else "python"
        if not re.search(r"Frontend selection: frontend=" + frontend + r"\b", log):
            raise SuiteError(f"missing {frontend} frontend selection")
        if frontend == "rust" and "Launching Rust frontend" not in log:
            raise SuiteError("Rust frontend launch missing")
        evidence["frontend"] = frontend
    evidence.update(_kv_allocation_evidence(case, log))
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

    counters = probe.metrics(text, position_width=width)
    probe.check_engines(counters, counters, expected_engines=1, expected_model=name, require_idle=True)
    if not all(key in counters for key in (*probe.SPEC_COUNTERS, probe.VERIFIED)):
        raise SuiteError("missing or inconsistent MTP counters")
    for total, position in ((probe.ACCEPTED, probe.ACCEPTED_POS), (probe.VERIFIED, probe.VERIFIED_POS)):
        values = [counters.get(f"{position}:{i}") for i in range(width)]
        if None in values or sum(values) != counters[total]:
            raise SuiteError("missing or inconsistent MTP counters")
    return counters


def _mtp_engine_fields(config, width, *, requested_spec=None):
    """Only one top-level Core spec may supply both the MTP method and width."""
    fields = list(_engine_fields(config))
    specs = [v for k, v in fields if k == "speculative_config"]
    if len(specs) != 1 or not specs[0].startswith("SpeculativeConfig(") or not specs[0].endswith(")"):
        raise SuiteError("missing or conflicting MTP engine configuration")
    spec = list(_engine_fields(specs[0][len("SpeculativeConfig("):-1]))
    if ([v for k, v in spec if k == "method"] != ["'mtp'"]
            or [v for k, v in spec if k == "num_spec_tokens"] != [str(width)]):
        raise SuiteError("engine did not select the requested MTP width and method")
    if requested_spec is not None:
        drafts = [v for k, v in spec if k == "model"]
        # Core may resolve a subfolder or model_weights for an implicit draft.
        # Only an explicit draft path must match the CLI literally.
        try:
            draft = ast.literal_eval(drafts[0]) if len(drafts) == 1 else None
        except (SyntaxError, ValueError) as exc:
            raise SuiteError("invalid MTP draft model") from exc
        requested = requested_spec.get("model")
        if not isinstance(draft, str) or not draft or (requested is not None and draft != requested):
            raise SuiteError("missing or conflicting MTP draft model")
    return fields


def _mtp_parallel_ranks(case, log):
    """Verify the requested group independently of the launch command."""
    from tools.vllm_parallel_profile import _startup, tp_process_group

    tp, pp, pcp, dcp = (case.get(axis, 1) for axis in ("tp", "pp", "pcp", "dcp"))
    ep = case.get("enable_expert_parallel", False)
    axes = dict(tensor_parallel_size=tp, pipeline_parallel_size=pp,
                data_parallel_size=1, decode_context_parallel_size=dcp)
    # Core omits PCP and EP in its engine repr. Confirm every axis using
    # both the startup arguments and the named workers of this process group.
    requested = dict(axes, prefill_context_parallel_size=pcp, enable_expert_parallel=ep)
    try:
        config, _ = tp_process_group(log, tp, ep=ep, pp=pp, pcp=pcp, dcp=dcp)
        args = _startup(log, fields=requested)
    except ValueError as exc:
        raise SuiteError(str(exc)) from exc
    fields = _mtp_engine_fields(config, case["mtp"])
    for key, value in requested.items():
        observed = args.get(key, False if key == "enable_expert_parallel" else 1)
        actual = [v for k, v in fields if k == key]
        if type(observed) is not type(value) or observed != value:
            raise SuiteError(f"unexpected MTP startup {key}")
        if (key in axes or actual) and actual != [str(value)]:
            raise SuiteError(f"unexpected MTP engine {key}")
    return list(range(pp))


def mtp_evidence(case, log, before, after):
    """Check parallel groups and MTP activity during G2-G4, excluding warmup."""
    from tools import vllm_mooncake_probe as probe

    pp, width = case.get("pp", 1), case["mtp"]
    log = strip_log_colors(log)
    ranks = []
    if max(case.get("tp", 1), pp, case.get("pcp", 1), case.get("dcp", 1)) > 1:
        ranks = _mtp_parallel_ranks(case, log)
    else:
        fields = _mtp_engine_fields(_single_engine_config(log), width)
        if [v for k, v in fields if k == "pipeline_parallel_size"] != [str(pp)]:
            raise SuiteError("engine did not select the requested PP and MTP configuration")
    delta = probe.speculative_deltas(before, after, width)
    if not delta[probe.ACCEPTED]:
        raise SuiteError("missing acceptance during MTP probe")
    # Short probes can verify every position without accepting the final token.
    # EvalScope and parallel acceptance windows still require every position.
    positions = probe.draft_position_deltas(before, after, width, require_all_accepted=False)
    return {"drafts": int(delta[probe.DRAFTS]), "draft_tokens": int(delta[probe.DRAFT_TOKENS]),
            "accepted_tokens": int(delta[probe.ACCEPTED]), "pp_ranks": ranks, **positions}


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
                if not snapshot[probe.DRAFTS]:
                    raise SuiteError("no warmup drafts observed")
                return snapshot
            return mtp_evidence(case, (output / "server.log").read_text(errors="replace"), before, snapshot)
        except (ValueError, OSError) as exc:
            if isinstance(exc, ValueError) and not str(exc).startswith("no "):
                raise
            if server.process.poll() is not None or time.monotonic() >= deadline:
                raise
        time.sleep(1)


def auto_fit_decisions(log, served):
    """Bind the served limit to the final Core decision, including a post-warmup re-fit."""
    decisions = []
    owner = final = None
    for raw in log.splitlines():
        if "Initializing a V1 LLM engine" in raw:
            match = re.match(r"^\(EngineCore(?:_DP\d+)? pid=[1-9]\d*\)", strip_log_colors(raw))
            if owner or not match:
                raise SuiteError("ambiguous auto-fit engine")
            owner = match[0]
        if "Auto-fit max_model_len:" not in raw and "reduced max_model_len from" not in raw:
            continue
        line = strip_log_colors(raw).strip()
        if not owner or not line.startswith(owner) or final is not None:
            raise SuiteError("unexpected auto-fit decision source or order")
        source = re.match(r"\s+(?:INFO|WARNING)\s+[^[]*\[(?:[\w/]+/)?kv_cache_planning\.py:\d+\]\s+",
                          line[len(owner):])
        if not source:
            raise SuiteError("unexpected auto-fit decision logger")
        message = line[len(owner) + source.end():]
        decisions.append(raw.strip())
        if message.endswith("; the final length is set after CUDA graph capture and warmup"):
            if len(decisions) != 1 or not message.startswith("Auto-fit max_model_len:"):
                raise SuiteError("unexpected tentative auto-fit decision")
            continue
        match = re.fullmatch(
            r"Auto-fit max_model_len: full model context length (\d+) fits in available KV cache memory \([^)]+\)|"
            r"Auto-fit max_model_len: using max_model_len=(\d+), which fits in the KV cache memory left "
            r"after CUDA graph capture and warmup \([^)]+\)\.|"
            r"Auto-fit max_model_len: attention-free model, using derived max_model_len=(\d+)|"
            r"--max-model-len auto reduced max_model_len from \d+ to (\d+) \([^)]+\)\.(?: Requests longer than .*)?",
            message,
        )
        if not match:
            raise SuiteError("unrecognized auto-fit decision")
        final = int(match[match.lastindex])
    if final is None or final != served:
        raise SuiteError("missing final auto-fit decision or served max_model_len mismatch")
    return decisions


def auto_fit_evidence(models, name, log):
    """Use the served value after warmup, including any extensible KV re-fit."""
    lengths = [row.get("max_model_len") for row in models.get("data", [])
               if isinstance(row, dict) and row.get("id") == name]
    if len(lengths) != 1 or type(lengths[0]) is not int or lengths[0] <= 0:
        raise SuiteError("missing or ambiguous served max_model_len")
    decisions = auto_fit_decisions(log, lengths[0])
    return {"requested": -1, "served": lengths[0], "decisions": decisions}


def _core_graph_rows(log, *, boundary_rows=None):
    """Only accept contiguous stats rows from a single API server."""
    server = re.compile(r"\(APIServer(?:_\d+)? pid=(\d+)\)")
    logger = re.compile(r"\[(?:[\w/]+/)?(\w+\.py):\d+\][ \t]*")
    marker = "**CUDAGraph Stats:**"
    pending = active = False
    table = 0
    sources = set()
    rows = []
    for line in log.splitlines():
        pid = server.search(line)
        source = pid.group(1) if pid else None
        prefix = logger.search(line)
        foreign = prefix and prefix.group(1) != "cuda_graph.py"
        if "- Mode: " in line:
            if foreign:
                return []
            sources.add(source)
            pending, active = True, False
        elif marker in line:
            if foreign or not pending or not line.rstrip().endswith(marker):
                return []
            sources.add(source)
            active, pending = pending, False
            table += 1
        elif active:
            # Core prefixes every line, including blank lines, with its logger.
            # Strip only a logger prefix. A layer dump can contain, for
            # example, "[kv_cache=fp8_e5m2] | ..." immediately after a table.
            body = (line[prefix.end():] if prefix else line).strip()
            if body.startswith("|") or re.match(r"[-+]?\d+\s*\|", body):
                if foreign or source not in sources:
                    return []
                if table == 1 and boundary_rows is not None:
                    boundary_rows.append(body)
                else:
                    rows.append(body)
            elif body:
                active = False
        if len(sources) > 1:
            # Never combine a prefill table with another server's decode.
            return []
    return rows


def parse_graph_row(row):
    """Parse a complete Core row. Only column labels and separators have no data."""
    if re.fullmatch(
        r"\|\s*Unpadded Tokens\s*\|\s*Padded Tokens\s*\|\s*Num Paddings\s*\|"
        r"\s*Runtime Mode\s*\|\s*Count\s*\||\|(?:-{3,}\|){5}", row,
    ):
        return None
    match = re.fullmatch(
        r"\|\s*([0-9]+)\s*\|\s*([0-9]+)\s*\|\s*([0-9]+)\s*\|\s*"
        r"(?:CUDAGraphMode\.)?(FULL|PIECEWISE|NONE)\s*\|\s*([0-9]+)\s*\|", row)
    if not match:
        raise ValueError("malformed graph statistics row")
    actual, padded, padding, count = map(int, match.group(1, 2, 3, 5))
    if not actual or actual + padding != padded or not count:
        raise ValueError("invalid graph padding or count")
    return match.group(4), actual, padded, count


def _worker_graph_rows(log, *, output_rank=None):
    """Each worker record is atomic. Never borrow a row from another log line."""
    record = re.compile(
        r"HCU worker dispatch dp=(\d+) rank=(\d+) - Mode: (?:CUDAGraphMode\.)?[A-Z_]+ "
        r"\*\*CUDAGraph Stats:\*\* (\|.*)$")
    sources = {}
    adjacent = False
    for line in log.splitlines():
        if "HCU worker dispatch dp=" in line:
            match = record.search(line)
            if not match:
                raise SuiteError("invalid worker dispatch record")
            dp, rank, row = match.groups()
            if output_rank is not None and (dp != "0" or rank != str(output_rank)):
                raise SuiteError(f"expected worker dispatch dp=0 rank={output_rank}, got dp={dp} rank={rank}")
            pid = re.search(r"\bpid=(\d+)\)", line)
            source = (rank, pid.group(1) if pid else None)
            if sources.setdefault(dp, source) != source:
                raise SuiteError("invalid worker dispatch source change")
            adjacent = True
            yield row.strip()
        elif (adjacent and line.lstrip().startswith("|")) or re.search(
                r"\[vllm_graph_worker\.py:\d+\]\s*\|", line):
            raise SuiteError("invalid worker dispatch statistics")
        elif line.strip():
            adjacent = False


def graph_evidence(log, *, expected_mode="FULL_AND_PIECEWISE", previous_log=None, output_rank=None,
                   exclude_buffered_table=False):
    """Parse Core's runtime table. Startup flags and capture alone are insufficient."""
    if previous_log is not None and (not previous_log or not log.startswith(previous_log)):
        raise SuiteError("graph logs do not belong to the same append-only run")
    # Use original offsets for the window. ANSI escapes count towards the raw prefix.
    full_log = strip_log_colors(log)
    capture = "Graph capturing finished in "
    captured = capture in full_log
    if previous_log is None:
        log = full_log
    else:
        log = strip_log_colors(log[len(previous_log):])
        if capture not in strip_log_colors(previous_log) or capture in log:
            raise SuiteError("graph window requires a stable, already captured service")
    # Core can narrow the graph mode inside each worker after the API
    # process has already recorded its requested mode. Keep the worker
    # decision as evidence even when it precedes the measured interval.
    adjustments = set(re.findall(
        r"CUDAGraphMode\.([A-Z_]+) is not supported with ([\w.]+) backend "
        r"\(support: AttentionCGSupport\.NEVER\); setting cudagraph_mode=(PIECEWISE|NONE)\b",
        full_log,
    ))
    # The API table can retain the original mode when the loaded model
    # has no piecewise capture path. Record Core's decision independently.
    adjustments.update(
        (requested, "Core", resolved)
        for requested, resolved in re.findall(
            r"\[(?:config/)?compilation\.py:\d+\] Cudagraph mode (FULL_AND_PIECEWISE|PIECEWISE) "
            r"requires piecewise capture, but the loaded model provides neither a "
            r"compiled submodule nor breakable CUDA graphs\. Overriding to "
            r"(FULL_DECODE_ONLY|NONE)\.",
            full_log,
        )
    )
    worker_tables = log.count("HCU worker dispatch dp=")
    if worker_tables and worker_tables != log.count("**CUDAGraph Stats:**"):
        raise SuiteError("mixed or incomplete graph statistics sources")
    modes = re.findall(r"- Mode: (?:CUDAGraphMode\.)?([A-Z_]+)", log)
    counts = dict.fromkeys(("FULL", "PIECEWISE", "NONE"), 0)
    # Core buffers observations until log(). A table printed after the
    # snapshot may still contain dispatches from before it. Strict windows
    # exclude that table. Short probes already drain it before their snapshot.
    # Atomic Rust worker records have no such aggregation boundary.
    exclude_first = exclude_buffered_table or expected_mode == "FULL_DECODE_ONLY"
    boundary = [] if previous_log is not None and exclude_first else None
    rows = (_worker_graph_rows(log, output_rank=output_rank) if worker_tables
            else _core_graph_rows(log, boundary_rows=boundary))
    batches = Counter()
    invalid = False
    excluded = Counter()
    for row in boundary or ():
        try:
            parsed = parse_graph_row(row)
        except ValueError:
            invalid = True
            continue
        if parsed is not None:
            excluded[parsed[0]] += parsed[3]
    for row in rows:
        try:
            parsed = parse_graph_row(row)
        except ValueError:
            if worker_tables:
                raise SuiteError("invalid worker dispatch statistics") from None
            invalid = True
            continue
        if parsed is None:
            if worker_tables:
                raise SuiteError("invalid worker dispatch statistics")
            continue
        mode, actual, padded, count = parsed
        if worker_tables and count != 1:
            raise SuiteError("invalid worker dispatch statistics")
        counts[mode] += count
        batches[mode, actual, padded] += count
    # Core FULL_DECODE_ONLY captures decode and leaves mixed batches eager.
    # NONE is legal, but cannot by itself establish a graph replay.
    expected = {"FULL_AND_PIECEWISE": {"FULL", "PIECEWISE"},
                "FULL_DECODE_ONLY": {"FULL"},
                "PIECEWISE": {"PIECEWISE"}, "FULL": {"FULL"}}
    if expected_mode not in expected:
        raise SuiteError("unsupported graph mode")
    used = {key for key in ("FULL", "PIECEWISE") if counts[key] > 0}
    issues = []
    if boundary is not None and not worker_tables:
        if not excluded:
            issues.append("no complete boundary table")
        for mode in sorted(set(excluded) - expected[expected_mode] - {"NONE"}):
            issues.append(f"unexpected {mode} dispatch at window boundary")
    if invalid:
        issues.append("invalid graph statistics row")
    if not captured:
        issues.append("no capture completion recorded")
    if set(modes) != {expected_mode}:
        logged = ", ".join(sorted(set(modes))) or "no mode"
        issues.append(f"expected {expected_mode}, logged {logged}")
    missing = sorted(expected[expected_mode] - used)
    missing_issues = []
    for mode in missing:
        if excluded[mode]:
            missing_issues.append(f"{mode} dispatch only in excluded boundary table")
        else:
            missing_issues.append(f"no {mode} dispatch observed")
    for mode in sorted(used - expected[expected_mode]):
        issues.append(f"unexpected {mode} dispatch")
    result = {"captured": captured, "modes": sorted(set(modes)), "dispatches": counts}
    if excluded:
        result["excluded_boundary_dispatches"] = dict(excluded)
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
    # A role can demonstrate its own dispatch without proving full coverage.
    # Never grant this exception for malformed evidence or a worker downgrade.
    if missing and not issues:
        result["missing_dispatches_only"] = missing
    if missing or issues:
        result["coverage_issues"] = missing_issues + issues
    result["verdict"] = "FAIL" if missing or issues else "PASS"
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
    clean = strip_log_colors(log)
    server = r"\(APIServer(?:_\d+)? pid=(\d+)\) "
    # Rust emits the decision from MainProcess and the dispatch table from
    # the worker extension. These are different processes by design.
    worker_stats = "tools.vllm_graph_worker.GraphDispatchWorker" in command
    logger = r"\(MainProcess pid=(\d+)\) " if worker_stats else server
    warnings = set(re.findall(
        rf"^(?:{logger})?WARNING .*\[(?:platforms/)?rocm\.py:\d+\] {re.escape(reason)}\s*$", clean, re.MULTILINE))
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


def _prefill_padding_matches(rows, sizes):
    # These short, sequential suite probes use one DP rank and fixed speculation.
    # Core takes the first compatible prefill bucket. FULL has its own decode grid.
    for row in rows:
        if row["mode"] == "PIECEWISE":
            index = bisect_left(sizes, row["tokens"])
            if index == len(sizes) or sizes[index] != row["padded"]:
                return False
    return True


def probe_graph_window(before, after, *, output_rank=0):
    """Keep only batches logged between the original probes' two snapshots."""
    if not before or not after.startswith(before):
        raise SuiteError("probe window requires an append-only server log")
    startup = before.decode(errors="replace")
    evidence = graph_evidence(after.decode(errors="replace"), output_rank=output_rank,
                              previous_log=startup)
    if evidence.get("source") == "worker_dispatch":
        try:
            worker_dispatches(startup, after[len(before):].decode(errors="replace"))
        except ValueError as exc:
            raise SuiteError(f"unverified probe worker: {exc}") from exc
    configs = [line for line in startup.splitlines() if "Initializing a V1 LLM engine" in line]
    if evidence["verdict"] == "PASS" and any(PREFILL_SIZES in line for line in configs):
        if not _prefill_padding_matches(evidence["batches"], _engine_prefill_sizes(configs)):
            evidence["verdict"] = "FAIL"
    # Keep the replay receipt independent of human-readable diagnostics.
    evidence.pop("coverage_issues", None)
    evidence.pop("missing_dispatches_only", None)
    evidence.update(start_byte=len(before), end_byte=len(after),
                    sha256=hashlib.sha256(after[len(before):]).hexdigest())
    return evidence


def recheck_probe_window(log, window, *, output_rank=0):
    """Reconstruct a saved measurement without counting later logprob replays."""
    if not isinstance(window, dict):
        raise SuiteError("missing probe graph window")
    start, end = window.get("start_byte"), window.get("end_byte")
    if (type(start) is not int or type(end) is not int or not 0 < start < end <= len(log)
            or probe_graph_window(log[:start], log[:end], output_rank=output_rank) != window):
        raise SuiteError("probe graph window differs from the server log")
    return window


def recheck_probe_dispatches(raw, run, inputs, *, output_rank=0):
    """Bind the original short requests to actual, unpadded dispatch lengths."""
    window = recheck_probe_window(raw, run.get("probe_graph_window"), output_rank=output_rank)
    if (window.get("source") == "worker_dispatch") != run["rust_requested"]:
        raise SuiteError("unexpected probe dispatch source")
    # Each prompt is shorter than a KV block and sent independently.
    prefills = Counter()
    for row in window["batches"]:
        if row["mode"] == "PIECEWISE":
            prefills[row["tokens"]] += row["count"]
    if window["verdict"] != "PASS" or prefills != Counter(size for _, size in inputs):
        raise SuiteError("probe window lacks matching prefill and decode evidence")
    # Ignore later replays, which are not part of the service snapshot either.
    log = raw[:window["end_byte"]].decode(errors="replace")
    if _service_graph_metrics(log, run["command"], output_rank=output_rank) != run.get("graphs"):
        raise SuiteError("service graph evidence differs from the probe snapshot")


def _service_graph_metrics(log, command, *, output_rank=0):
    evidence = graph_evidence(log, output_rank=output_rank)
    restriction = _pcp_restriction(log, command)
    if restriction:
        evidence["pcp_restriction"] = restriction
    return evidence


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


_PREFIX_GATES = ("prefix-cache", "prefix-extension", "prefix-boundaries", "prefix-suffixes")


def _valid_prefix_row(row, *, extended):
    """Recheck saved probe evidence before comparing two successful runs."""
    if (not isinstance(row, dict) or row.get("verdict") != "PASS"
            or row.get("identical_token_ids") is not True or "first_mismatch_1based" in row):
        return False
    hits = row.get("hits")
    size = row.get("prompt_tokens")
    if (type(size) is not int or size <= 0 or not isinstance(hits, list)
            or len(hits) != (4 if extended else 3) or any(type(n) is not int for n in hits)
            or hits[0] != 0 or hits[2] != 0 or hits[1] <= 0):
        return False
    if not extended:
        return "extended_tokens" not in row and hits[1] <= size
    full = row.get("extended_tokens")
    # The primer may have generated up to eight more common tokens.
    return (type(full) is int and full > size and hits[1] <= min(size + 8, full)
            and 0 < hits[3] <= full)


def _prefix_reference(run, gate):
    """Compare independent cold requests, never engine-specific hit counts."""
    receipt = run.get(gate.replace("-", "_"))
    if not isinstance(receipt, dict) or receipt.get("verdict") != "PASS":
        return None
    digest = receipt.get("cold_reference_sha256")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        return None
    if gate == "prefix-suffixes":
        from tools.vllm_prefix_probe import suffix_layout

        unit, size = receipt.get("match_unit"), receipt.get("reference_tokens")
        rows = receipt.get("suffixes")
        if (type(unit) is not int or unit < 10 or type(size) is not int or size < 6 * unit
                or not isinstance(rows, list) or len(rows) != unit):
            return None
        primer_size, warm, replay = suffix_layout(size, unit)
        refs = []
        for n, row in enumerate(rows, 1):
            if (not _valid_prefix_row(row, extended=True)
                    or row.get("prompt_tokens") != primer_size or type(row.get("suffix_tokens")) is not int
                    or row.get("suffix_tokens") != n or row.get("extended_tokens") != replay + n
                    or row.get("hits") != [0, warm, 0, replay]
                    or not isinstance(row.get("cold_reference_sha256"), str)
                    or not re.fullmatch("[0-9a-f]{64}", row["cold_reference_sha256"])):
                return None
            refs.append(row["cold_reference_sha256"])
        if len(set(refs)) != unit or refs[size - replay - 1] != digest:
            return None
        return size, tuple(refs)
    if gate == "prefix-boundaries":
        from tools.vllm_prefix_probe import boundary_layout

        unit = receipt.get("match_unit")
        rows = receipt.get("boundaries")
        if (type(unit) is not int or unit < 10 or not isinstance(rows, list) or len(rows) != 2
                or receipt.get("identical_cold_outputs") is not True
                or any(not _valid_prefix_row(row, extended=True)
                       or row.get("cold_reference_sha256") != digest for row in rows)):
            return None
        size = rows[0]["extended_tokens"]
        if size < 6 * unit:
            return None
        for row, (boundary, primer) in zip(rows, boundary_layout(size, unit)):
            _, warm, _, replay = row["hits"]
            if (row["extended_tokens"] != size or row["prompt_tokens"] != primer
                    or type(row.get("expected_warm_hits")) is not int
                    or row["expected_warm_hits"] != boundary or warm != boundary
                    or replay < boundary or replay % unit):
                return None
        return digest, unit, size
    if not _valid_prefix_row(receipt, extended=gate == "prefix-extension"):
        return None
    return digest, receipt["prompt_tokens"], receipt.get("extended_tokens")


_BATCH_FLAGS = ("VLLM_BATCH_INVARIANT", "FA_BATCH_INVARIANCE_ENABLE")


def batch_invariance_env():
    """Record requested switches only, without changing service defaults."""
    flags = {key: os.environ[key] for key in _BATCH_FLAGS if key in os.environ}
    if not _valid_batch_flags(flags):
        raise SuiteError("unsupported batch invariance flag in validation environment")
    return flags


def _valid_batch_flags(flags):
    return isinstance(flags, dict) and all(
        k in _BATCH_FLAGS and v in ("0", "1", "true", "false", "True", "False")
        for k, v in flags.items()
    )


def _same_batch_settings(first, second):
    # Legacy reports can be compared to one another for analysis. The
    # default CI gate separately requires explicit receipts on both arms.
    field = "batch_invariance_env"
    if field not in first and field not in second:
        return True
    return _valid_batch_flags(first.get(field)) and first.get(field) == second.get(field)


def _paired_gates(first, second):
    left, right = first["gates"], second["gates"]
    gates = {key: "PASS" if left.get(key) == right.get(key) == "PASS" else "FAIL"
             for key in (*GATES, "warmup", "MTP", "sampling", "tools", "probe-logprobs", "aiter-experts",
                         "context-limit", *_PREFIX_GATES)
             if key in GATES or key in left or key in right}
    if "context-limit" in gates or any("context_length" in arm for arm in (first, second)):
        from tools.vllm_context_limit import verify_receipt

        try:
            if first.get("served_model_name") == second.get("served_model_name"):
                raise ValueError("auto-fit pair reused one service alias")
            for arm in (first, second):
                verify_receipt(arm)
        except ValueError:
            gates["context-limit"] = "FAIL"
    if (_placement(first) != _placement(second) or not _same_batch_settings(first, second)
            or first.get("chat_options") != second.get("chat_options")):
        gates["G1-launch"] = "FAIL"
    if gates.get("aiter-experts") == "PASS":
        left = first.get("runtime", {}).get("aiter_experts")
        if not left or left != second.get("runtime", {}).get("aiter_experts"):
            gates["aiter-experts"] = "FAIL"
    if "prefix-boundaries" in gates:
        # Two receipts from before the length sweep do not prove coverage.
        gates.setdefault("prefix-suffixes", "FAIL")
    for gate in _PREFIX_GATES:
        if gates.get(gate) == "PASS":
            ref = _prefix_reference(first, gate)
            if ref is None or ref != _prefix_reference(second, gate):
                gates[gate] = "FAIL"
    return gates


def _placement(run):
    fields = ("devices", "tp", "enable_expert_parallel", "architectures",
              "requested_kv_cache_dtype", "kv_cache_dtype")
    if "aiter-experts" in run.get("gates", {}):
        fields += ("fp8_weights",)
    return {key: run[key] for key in fields if key in run}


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


def _probe_window_passed(run):
    """Check the original dispatches against the service snapshot, before any replay."""
    window, service = run.get("probe_graph_window"), run.get("graphs")
    if not isinstance(window, dict) or not isinstance(service, dict):
        return False
    start, end = window.get("start_byte"), window.get("end_byte")
    digest = window.get("sha256")
    if (type(start) is not int or type(end) is not int or not 0 < start < end
            or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
        return False
    # recheck_probe_window verifies the raw bytes when the log is available.
    # In a saved pair, each original batch must also occur in the service log.
    source = "worker_dispatch" if run.get("rust_requested") else None
    available = Counter()
    for data, sign in ((service, 1), (window, -1)):
        if (data.get("verdict") != "PASS" or data.get("captured") is not True
                or data.get("modes") != ["FULL_AND_PIECEWISE"] or data.get("source") != source
                or not isinstance(data.get("batches"), list)):
            return False
        counts = dict.fromkeys(("FULL", "PIECEWISE", "NONE"), 0)
        for row in data["batches"]:
            if not isinstance(row, dict):
                return False
            mode, tokens, padded, count = (row.get(k) for k in ("mode", "tokens", "padded", "count"))
            if (not isinstance(mode, str) or mode not in counts
                    or not all(type(n) is int and n > 0 for n in (tokens, padded, count)) or padded < tokens):
                return False
            available[mode, tokens, padded] += sign * count
            counts[mode] += count
        if not counts["FULL"] or not counts["PIECEWISE"] or counts != data.get("dispatches"):
            return False
    runtime, command = run.get("runtime", {}), run.get("command", [])
    if not isinstance(runtime, dict) or not isinstance(command, list):
        return False
    sizes = runtime.get(PREFILL_SIZES)
    if "--compilation-config" in command:
        try:
            config = json.loads(command[command.index("--compilation-config") + 1])
        except (IndexError, TypeError, ValueError):
            return False
        if not isinstance(config, dict) or (PREFILL_SIZES in config and (
                not _valid_prefill_sizes(config[PREFILL_SIZES]) or sizes != config[PREFILL_SIZES])):
            return False
    if PREFILL_SIZES in runtime:
        if not _valid_prefill_sizes(sizes) or not _prefill_padding_matches(window["batches"], sizes):
            return False
    elif "performance_mode" in runtime or "--performance-mode" in command:
        return False
    return all(n >= 0 for n in available.values())


def _graph_launch_key(run, eager):
    """Normalize only the per-launch fields and the graph-specific flags of server_argv."""
    cmd = run.get("command")
    if not isinstance(cmd, list) or len(cmd) < 10 or not all(isinstance(x, str) for x in cmd):
        return None
    if (not isinstance(run.get("id"), str) or not run["id"] or not cmd[2]
            or cmd[:8] != ["vllm", "serve", run.get("model_path"), "--served-model-name",
                    run.get("served_model_name"), "--host", "127.0.0.1", "--port"]
            or not cmd[8].isascii() or not cmd[8].isdigit() or len(cmd[8]) > 5
            or not 0 < int(cmd[8]) <= 65535):
        return None
    flags = [part.split("=", 1)[0] for part in cmd if part.startswith("--")]
    worker = not eager and run.get("rust_requested") is True
    if (len(flags) != len(set(flags)) or ("--enforce-eager" in flags) != eager
            or ("--cudagraph-metrics" in flags) == eager
            or ("--worker-extension-cls" in flags) != worker):
        return None
    args = cmd[9:]
    # As in launch_matches, only the old Rust tool-parser suffix has an
    # optional flag. It is required by Python and ignored by Rust 0.36.
    if run.get("rust_requested") and args[-3:-1] == ["--enable-auto-tool-choice", "--tool-call-parser"]:
        del args[-3]
    try:
        args.remove("--enforce-eager" if eager else "--cudagraph-metrics")
        if worker:
            start = args.index("--worker-extension-cls")
            if args[start + 1] != "tools.vllm_graph_worker.GraphDispatchWorker":
                return None
            del args[start:start + 2]
        if "--compilation-config" in flags:
            start = args.index("--compilation-config")
            compiler = json.loads(args[start + 1])
            # Explicit operator overrides apply to both arms. Capture grids
            # and the compiler backend only apply to the graph arm.
            paired = _paired_ops(compiler)
            if not _graph_diagnostic(compiler) or (eager and compiler != paired):
                return None
            del args[start:start + 2]
            if paired:
                args[start:start] = ["--compilation-config", json.dumps(paired, sort_keys=True)]
    except (ValueError, IndexError, TypeError):
        return None
    return run.get("id"), cmd[2], args


def _same_graph_pair(eager, graph):
    names = {"eager": eager.get("served_model_name"), "graph": graph.get("served_model_name")}
    if (not all(isinstance(name, str) and name for name in names.values())
            or names["eager"] == names["graph"]
            or any(run.get("graph_services") != names for run in (eager, graph))):
        return False
    reference = _graph_launch_key(eager, True)
    return reference is not None and reference == _graph_launch_key(graph, False)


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
    # The implicit Python default may omit runtime.frontend on both arms.
    # Explicit selections have a launch receipt and must match on both arms.
    rust = default.get("rust_requested")
    runtimes = [run.get("runtime", {}) for run in (eager, default)]
    same_frontend = (type(rust) is bool and eager.get("rust_requested") is rust
                     and all(isinstance(runtime, dict) for runtime in runtimes))
    if same_frontend and (rust or any("frontend" in runtime for runtime in runtimes)):
        same_frontend = all(runtime.get("frontend") == ("rust" if rust else "python")
                            for runtime in runtimes)
    same_launch = _same_graph_pair(eager, default)
    if not same_launch:
        gates["G1-launch"] = "FAIL"
    covered = (same_launch and same_frontend and gates["G1-launch"] == "PASS"
               and default["gates"].get("G5-graph") == "PASS"
               and _probe_window_passed(default))
    gates["G5-graph"] = "PASS" if same_config and parity and covered else "FAIL"
    report = {"gates": gates, "graphs": evidence,
              "same_model_config": same_config, "same_graph_pair": same_launch, "probe_parity": parity,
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
        if same_launch and same_config and gates["G1-launch"] == "PASS" and same_frontend:
            diagnostics = _top5_diagnostics(eager["probe_logprobs"], default["probe_logprobs"])
            if diagnostics is not None:
                report["top5_diagnostics"] = diagnostics
    ok = eager["verdict"] == default["verdict"] == "PASS" and set(gates.values()) == {"PASS"}
    report["verdict"] = "PASS" if ok else "FAIL"
    return report


def _declares_fp8(config):
    for section in (config, config.get("text_config") or {}):
        for field in ("quantization_config", "compression_config"):
            quant = section.get(field) or {}
            if str(quant.get("quant_method")).lower() in {"fp8", "modelopt_fp8", "fbgemm_fp8"}:
                return True
            for group in (quant.get("config_groups") or {}).values():
                weights = group.get("weights") or {}
                if weights.get("type") == "float" and weights.get("num_bits") == 8:
                    return True
    return False


def _checkpoint_shards(path):
    """Include nested shards named by the HF index without scanning unrelated models."""
    shards = set(path.glob("*.safetensors"))
    index = path / "model.safetensors.index.json"
    if index.is_file():
        try:
            mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise SuiteError(f"cannot inspect checkpoint index {index}") from exc
        if (not isinstance(mapping, dict) or not mapping
                or not all(isinstance(name, str) for name in mapping.values())):
            raise SuiteError(f"invalid weight_map in {index}")
        for name in set(mapping.values()):
            shard = Path(name)
            if (shard.anchor or ".." in shard.parts or shard.suffix != ".safetensors"
                    or not (path / shard).is_file()):
                raise SuiteError(f"invalid or missing checkpoint shard {name!r}")
            shards.add(path / shard)
    return sorted(shards)


def _tensor_dtypes(path):
    """Read shard headers without allocating weights or initializing a device."""
    from safetensors import SafetensorError, safe_open
    for shard in _checkpoint_shards(path):
        try:
            with safe_open(shard, framework="np") as tensors:
                for key in tensors.keys():
                    yield key, tensors.get_slice(key).get_dtype()
        except (OSError, SafetensorError) as exc:
            raise SuiteError(f"cannot inspect checkpoint shard {shard}: {exc}") from exc


def expert_weight_format(config, seen, *, headers=None):
    """Distinguish target expert storage from compute dtype and draft layers."""
    quant = config.get("quantization_config") or (config.get("text_config") or {}).get("quantization_config") or {}
    method = quant.get("quant_method")
    if seen == {"BF16"} and not method:
        return "bf16"
    if any(dtype.startswith("F8") for dtype in seen) and all(
            dtype == "BF16" or dtype.startswith("F8") for dtype in seen):
        return "fp8"
    if method == "slimquant_w4a8" and seen - {"BF16"} == {"I8"}:
        return "slimquant"
    if method == "compressed-tensors" and seen == {"packed:I32", "I8"} and headers is not None:
        _check_int8_draft(config, headers)
        return "w4a8"
    if method == "compressed-tensors" and seen - {"BF16"} == {"packed:I32"}:
        for group in (quant.get("config_groups") or {}).values():
            weights = group.get("weights") or {}
            inputs = group.get("input_activations") or {}
            if (weights.get("type") == inputs.get("type") == "int"
                    and weights.get("num_bits") == 4 and inputs.get("num_bits") == 8):
                return "w4a8"
    raise SuiteError(f"unverified expert storage: {method}, {sorted(seen)}")


def _channel_group(group, bits):
    def integer(spec, width, strategy, dynamic):
        return (isinstance(spec, dict) and spec.get("type") == "int" and spec.get("num_bits") == width
                and spec.get("strategy") == strategy and spec.get("dynamic") is dynamic
                and spec.get("symmetric") is True)

    return (isinstance(group, dict)
            and group.get("format") == ("pack-quantized" if bits == 4 else "int-quantized")
            and integer(group.get("weights"), bits, "channel", False)
            and integer(group.get("input_activations"), 8, "token", True))


def _check_int8_draft(config, headers):
    """Separate appended or standalone MTP storage from the packed target.

    Check physical storage only. Core and Plugin resolve the actual CT rules.
    """
    text = config.get("text_config") or config
    quant = config.get("quantization_config") or text.get("quantization_config") or {}
    groups = quant.get("config_groups") or {}
    if (quant.get("quantization_status") != "compressed"
            or (text.get("quantization_config") or quant) != quant
            or not isinstance(groups, dict)
            or not all(any(_channel_group(g, width) and g.get("targets") for g in groups.values())
                       for width in (4, 8))):
        raise SuiteError("expected both packed W4A8 and channel INT8 CT groups")

    depth = text.get("num_hidden_layers")
    drafts = text.get("num_nextn_predict_layers", text.get("mtp_num_hidden_layers"))
    experts = text.get("n_routed_experts", text.get("num_experts"))
    if (any(type(n) is not int or n <= 0 for n in (depth, drafts, experts))
            or text.get("mtp_num_hidden_layers", drafts) != drafts):
        raise SuiteError("invalid target depth, MTP depth or routed expert count")

    packed = {"weight_packed": {"I32"}, "weight_shape": {"I32", "I64"},
              "weight_scale": {"BF16", "F32"}}
    int8 = {"weight": {"I8"}, "weight_scale": {"BF16", "F32"}}
    # Count distinct slots in each layer without assuming all target layers are MoE.
    pattern = re.compile(r"((?:\w+\.)*)layers\.(0|[1-9]\d*)\.mlp\.experts\."
                         r"(0|[1-9]\d*)\.(gate_proj|up_proj|down_proj)\.(\w+)")
    target, draft = Counter(), Counter()
    for name, dtype in headers.items():
        match = pattern.fullmatch(name)
        if not match:
            raise SuiteError(f"unrecognized mixed expert tensor {name}")
        root, layer, expert, _, field = match.groups()
        index = int(layer)
        separate = root == "mtp."
        is_draft = separate or index >= depth
        if is_draft and not separate:
            index -= depth
        schema = int8 if is_draft else packed
        if (int(expert) >= experts or (is_draft and index >= drafts)
                or dtype not in schema.get(field, ())):
            raise SuiteError(f"invalid mixed expert tensor {name}: {dtype}")
        counts = draft if is_draft else target
        counts[(root, index)] += 1
    roots = {root for root, _ in target}
    draft_roots = {root for root, _ in draft}
    if (len(roots) != 1 or len(draft_roots) != 1
            or (roots != draft_roots and draft_roots != {"mtp."})
            or len(draft) != drafts
            or any(n != experts * 3 * len(packed) for n in target.values())
            or any(n != experts * 3 * len(int8) for n in draft.values())):
        raise SuiteError("incomplete or ambiguous packed target and INT8 draft experts")
    # Check for a missing entire layer when the checkpoint declares a dense
    # prefix followed by MoE at every layer. Other layouts may be interleaved.
    if text.get("moe_layer_freq") == 1 and "first_k_dense_replace" in text:
        first = text["first_k_dense_replace"]
        if (type(first) is not int or not 0 <= first < depth
                or len(target) != depth - first or any(i < first for _, i in target)):
            raise SuiteError("packed experts do not cover the declared target layers")


def _check_w8a8(config, tensors):
    """Verify channel INT8 Linear checkpoints, including dense models without experts."""

    nested = (config.get("text_config") or {}).get("quantization_config")
    quant = config.get("quantization_config") or nested
    groups = quant.get("config_groups") if isinstance(quant, dict) else None
    group = next(iter(groups.values())) if isinstance(groups, dict) and len(groups) == 1 else None
    # Mixed W4A8 models can also have channel INT8 attention projections.
    if (not isinstance(group, dict) or (nested and nested != quant)
            or quant.get("quant_method") != "compressed-tensors"
            or quant.get("format") != "int-quantized"
            or quant.get("quantization_status") != "compressed"
            or group.get("targets") != ["Linear"]
            or not _channel_group(group, 8)):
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
    fp8 = _declares_fp8(config)
    if expected == "w8a8":
        if fp8:
            raise SuiteError("expected w8a8 weights, found an FP8 weight declaration")
        _check_w8a8(config, _tensor_dtypes(path))
        return False
    if expected is None:
        return fp8 or any(dtype.startswith("F8") for _, dtype in _tensor_dtypes(path))
    seen = set()
    expert_headers = {} if expected == "w4a8" else None
    tensors = _tensor_dtypes(path)
    if expected == "bf16":
        # Keep only header metadata, so each shard is opened once.
        tensors = list(tensors)
    for name, dtype in tensors:
        fp8 |= dtype.startswith("F8")
        if expert_headers is not None and ".experts." in name:
            if name in expert_headers:
                raise SuiteError(f"duplicate expert tensor {name}")
            expert_headers[name] = dtype
        if ".experts." in name and name.endswith((".weight", ".weight_packed", ".down_proj", ".gate_up_proj")):
            seen.add("packed:" + dtype if name.endswith(".weight_packed") else dtype)
    if expected == "bf16" and not seen and not fp8:
        dense_bf16_weight_count(config, tensors)
        return False
    actual = expert_weight_format(config, seen, headers=expert_headers)
    if actual != expected or fp8 != (expected == "fp8"):
        raise SuiteError(f"expected {expected} weights, found {actual}, FP8 present={fp8}")
    return fp8


def _device_arches(env):
    # Match the serving process's device remapping and check every rank.
    child = {**os.environ, **env}
    isolate_service_path(child)
    probe = subprocess.run(
        [sys.executable, "-P", "-c",
         "import json, torch; print(json.dumps([torch.cuda.get_device_properties(i)"
         ".gcnArchName.split(':')[0] for i in range(torch.cuda.device_count())]))"],
        env=child, capture_output=True, text=True, timeout=120,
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
    if "aiter_experts" in case:
        result["gates"]["aiter-experts"] = "FAIL"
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
        if "_graph_services" in case:
            result["graph_services"] = case["_graph_services"]
            name = result["graph_services"]["eager" if case["eager"] else "graph"]
        else:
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
        elif "aiter_experts" in case:
            arches = _device_arches(env)
            result["architectures"] = arches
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
            if case.get("aiter_experts", {}).get("target") == "CTChannelFp8Experts" and not result["fp8_weights"]:
                raise SuiteError("AITER FP8 case requires FP8 checkpoint weights")
            if expected:
                result["weight_format"] = expected
            # A long eager or frontend run can outlive the initial CI reservation check.
            require_idle(visibility, retries=RELEASE_RECHECKS)
        if "rust" in case:
            env["VLLM_USE_RUST_FRONTEND"] = "1" if case["rust"] else "0"
        result["rust_requested"] = case.get("rust", False)
        result["batch_invariance_env"] = batch_invariance_env()
        result["workers"] = workers
        base = f"http://127.0.0.1:{port}"
        started = time.monotonic()
        with OwnedServer(command, output/"server.log", env) as server:
            result["pid"] = server.process.pid
            if isinstance(getattr(server, "shutdown", None), dict):
                result["shutdown"] = server.shutdown
            ready = None
            try:
                wait_ready(server, base, name, startup_timeout)
                ready = round(time.monotonic() - started, 3)
            finally:
                startup_log = (output/"server.log").read_text(errors="replace")
                result["startup"] = startup_metrics(startup_log, case.get("weight_loading", "default"), ready)
            if "_graph_services" in case:
                paired_engine_config(startup_log, case, path, name)
            verify = ("rust" in case or "expected_weight_format" in case or case.get("expected_dtype")
                      or case.get("kv_cache_dtype", "auto") != "auto"
                      or any(case.get(k) for k in ("numa_bind", "extensible_kv", "awq", "compilation_config",
                                                   "kernel_config", "performance_mode")))
            model_config = json.loads((path/"config.json").read_text(encoding="utf-8")) if verify else {}
            runtime = runtime_evidence(case, startup_log, model_config, served_path=path)
            if runtime:
                result["runtime"] = runtime
            if "aiter_experts" in runtime:
                result["gates"]["aiter-experts"] = "PASS"
            if case.get("max_model_len") == -1:
                result["gates"]["context-limit"] = "FAIL"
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
            if "chat_presence_penalty" in case:
                chat_options["presence_penalty"] = case["chat_presence_penalty"]
            result["chat_options"] = chat_options
            try:
                chat(base, name, "Say hello in one short sentence.", **chat_options)
            except TruncatedCompletion as exc:
                # Keep a failed warmup fatal to acceptance, but don't discard
                # independent probes or skip graceful teardown of a live server.
                # Transport errors may leave live requests and still abort.
                result["gates"]["warmup"] = "FAIL"
                result["error"] = str(exc)
                result.setdefault("errors", {})["warmup"] = str(exc)
                if server.process.poll() is not None:
                    raise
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
                window = not case.get("eager")
                if window:
                    result["gates"]["G5-graph"] = "FAIL"
                    worker_dispatch = "--worker-extension-cls" in command
                    before_probes = _probe_snapshot(output/"server.log", worker_dispatch=worker_dispatch)
                result["graph_probes"] = exercise_graphs(base, name, receipts=receipts)
                if window:
                    # _probe_snapshot already drains the Core statistics interval.
                    # Freeze both views from the same bytes before diagnostic traffic.
                    after_probes = _probe_snapshot(output/"server.log", worker_dispatch=worker_dispatch)
                    output_rank = graph_output_rank(case)
                    result["graphs"] = _service_graph_metrics(
                        after_probes.decode(errors="replace"), command, output_rank=output_rank)
                    result["probe_graph_window"] = probe_graph_window(
                        before_probes, after_probes, output_rank=output_rank)
                    if _probe_window_passed(result):
                        result["gates"]["G5-graph"] = "PASS"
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
                    if "prefix_match_unit" in case:
                        unit = case["prefix_match_unit"]
                        for gate, options in (("prefix-boundaries", dict(sweep_match_unit=unit)),
                                              ("prefix-suffixes", dict(sweep_suffix_unit=unit))):
                            result["gates"][gate] = "FAIL"
                            receipt = vllm_prefix_probe.run(name, port, **options)
                            result[gate.replace("-", "_")] = receipt
                            # Compare the full continuation from the text and
                            # tokenized controls even if other suffixes differ.
                            if (receipt["match_unit"] == unit and receipt["cold_reference_sha256"]
                                    == result["prefix_extension"]["cold_reference_sha256"]
                                    and _prefix_reference(result, gate) is not None):
                                result["gates"][gate] = "PASS"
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
                        # Persist the full status list even when a request failed.
                        vllm_observation._validate_gsm8k(result["observation"]["gsm8k"], "candidate")
                except (OSError, ValueError, TypeError, KeyError, IndexError, ZeroDivisionError) as exc:
                    result["observation_error"] = str(exc)
            if case.get("max_model_len") == -1:
                # Run after scoring. The overflow control intentionally returns 400.
                from tools import vllm_context_limit

                result["context_limit"] = vllm_context_limit.run(name, port, result["context_length"]["served"])
                result["gates"]["context-limit"] = result["context_limit"]["verdict"]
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
        if {"hf_overrides", "compilation_config", "kernel_config", "performance_mode", "probe_logprobs",
                "_graph_services"} & model.keys():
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
        if "chat_presence_penalty" in model:
            penalty = model["chat_presence_penalty"]
            if type(penalty) not in (int, float) or not -2 <= penalty <= 2:
                raise SuiteError(f"invalid chat_presence_penalty: {mid}")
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
        if "expected_kv_allocation" in model and (
                model["expected_kv_allocation"] not in ("extended", "address_fallback")
                or "extensible_kv" in model or "kv_cache_memory_bytes" in model):
            raise SuiteError(f"invalid automatic KV allocation expectation: {mid}")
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
                     "verify_dense_attention", "verify_mtp_attention", "enable_mamba_shared_prefix_checkpoint",
                     "verify_prefix_cache",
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
        if "aiter_experts" in model:
            spec = model["aiter_experts"]
            if (not isinstance(spec, dict) or set(spec) != {"target", "layers", "draft"}
                    or type(spec["layers"]) is not int or spec["layers"] < 1
                    or any(not isinstance(spec[k], str) or spec[k] not in _AITER_EXPERTS
                           for k in ("target", "draft"))
                    or model.get("moe_backend") != "aiter" or model.get("mtp") != 3
                    or model.get("enable_expert_parallel") or any(
                        model.get(axis, 1) != 1 for axis in ("pp", "pcp", "dcp"))):
                raise SuiteError(f"invalid aiter_experts or incompatible TP/MTP3 settings: {mid}")
        if model.get("verify_dense_attention") and (
            "mtp" in model or model.get("attention_backend") not in ("FLASH_ATTN", "TRITON_ATTN")
        ):
            raise SuiteError(f"verify_dense_attention requires an explicit dense backend without MTP: {mid}")
        if model.get("verify_mtp_attention"):
            backend = model.get("attention_backend")
            packed = backend == "FLASHMLA_SPARSE" and model.get("kv_cache_dtype") == "fp8_ds_mla"
            if "mtp" not in model or (backend not in ("FLASH_ATTN", "TRITON_ATTN") and not packed):
                raise SuiteError(f"verify_mtp_attention requires MTP and a dense or packed sparse backend: {mid}")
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
    parser.add_argument("--graph-frontend", choices=("python", "rust"),
                        help="use one frontend for both graph comparison arms unless the manifest conflicts")
    parser.add_argument("--probe-logprobs", action="store_true",
                        help="repeat the two graph probes after measuring G5 and record top-5 logprobs")
    pair.add_argument("--compare-frontends", action="store_true",
                        help="run the same cases sequentially with Python and Rust")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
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
    if args.graph_frontend and not args.compare_graphs:
        parser.error("--graph-frontend requires --compare-graphs")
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
    if args.graph_frontend:
        rust = args.graph_frontend == "rust"
        for case in cases:
            if case["id"] in ids and case.get("rust", rust) is not rust:
                parser.error(f"--graph-frontend conflicts with the manifest for {case['id']}")
    if (not re.fullmatch(r"(?:0|[1-9]\d*)(?:,(?:0|[1-9]\d*))*", args.devices)
            or len(set(args.devices.split(','))) != len(args.devices.split(','))):
        parser.error("devices must be unique explicit numeric IDs")
    devices = list(map(int, args.devices.split(',')))
    summary = {"framework": "vllm", "layer": "L2", "models": {}, "items": {}, "verdict": "FAIL"}
    summary["placements"] = {}
    if args.graph_frontend:
        summary["graph_frontend"] = args.graph_frontend
    summary["unselected_explicit"] = [c["id"] for c in cases if c.get("explicit_only") and c["id"] not in ids]
    try:
        summary["packages"] = runtime_packages()
        if any("aiter_experts" in c for c in cases if c["id"] in ids):
            check_versions(summary["packages"], require_plugin=True)
        for mid in ids:
            case = next(case for case in cases if case["id"] == mid)
            if args.no_async_scheduling:
                case = dict(case, no_async_scheduling=True)
            if args.weight_loading is not None:
                case = dict(case, weight_loading=args.weight_loading)
            if args.compare_graphs:
                reference_name, graph_name = "eager", "default"
                overrides = {}
                if args.graph_frontend:
                    case = dict(case, rust=args.graph_frontend == "rust")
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
                # Bind both service identities before either starts, including
                # when simultaneous CI runs use the same checkpoint and cards.
                names = {role: f"ci-{mid}-{uuid.uuid4().hex}" for role in ("eager", "graph")}
                case = dict(case, _graph_services=names, **overrides)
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
