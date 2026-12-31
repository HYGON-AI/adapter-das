# SPDX-License-Identifier: Apache-2.0
"""Verify native vLLM TP2 preload reuse across two serial, independent servers."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request

from tools import vllm_model_suite as suite
from tools.hcu_ci_preflight import _ids, check_devices
from tools.vllm_gate_process import install_sigterm_handler, terminate_owned_group
from tools.vllm_mooncake_ci import HOST, free_ports
from tools.vllm_parallel_profile import _startup
from tools.vllm_runtime_versions import check_versions
from tools.vllm_upstream_gate import write_json


def environment(devices):
    selected = _ids(devices)
    if len(selected) != 2:
        raise ValueError("two distinct reserved HCU IDs required")
    env = dict(os.environ)
    if "HCU_GPU_IDS" in env and not set(selected).issubset(_ids(env["HCU_GPU_IDS"])):
        raise ValueError("--devices outside HCU_GPU_IDS reservation")
    for key in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        if env.setdefault(key, devices) != devices:
            raise ValueError(f"{key} must match --devices")
    for key in ("ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        if key in env:
            raise ValueError(f"cannot safely remap {key}")
    for key in ("HCU_ADAPTER_HOST", "VLLM_PLUGINS", "HCU_ADAPTER_VLLM_REQUIRED_EXTENSIONS",
                "HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES"):
        env.pop(key, None)
    suite.isolate_service_path(env)
    env["HF_HUB_OFFLINE"] = "1"
    return env


def placement(env, directory):
    # Resolve the UUID-derived target sockets in the same device namespace as
    # the two commands. Do not initialize an HCU in the controller.
    code = """
import json, sys, torch
from vllm.platforms import current_platform
from vllm.preload.protocol import get_socket_path
if torch.cuda.device_count() != 2:
    raise RuntimeError("expected two visible HCUs")
ids = [current_platform.get_device_uuid(i) for i in range(2)]
if not all(ids) or len(set(ids)) != 2:
    raise RuntimeError("missing or duplicate HCU UUID")
print(json.dumps([[torch.cuda.get_device_properties(i).gcnArchName.split(':')[0],
                   get_socket_path(uid, sys.argv[1])] for i, uid in enumerate(ids)]))
"""
    result = subprocess.run([sys.executable, "-P", "-c", code, directory], env=env, check=True,
                            stdout=subprocess.PIPE, text=True, timeout=120)
    ranks = json.loads(result.stdout.splitlines()[-1])
    arches, paths = zip(*ranks, strict=True)
    if len(arches) != 2 or len(set(arches)) != 1 or len(set(paths)) != 2:
        raise ValueError("expected two distinct sockets on matching HCUs")
    return list(arches), list(paths)


def clean_log(path):
    if any(suite._shutdown_diagnostics(path)):
        raise ValueError(f"{path.name}: shutdown escalation, leaked bindings or device fault")
    text = re.sub(r"\x1b\[[0-9;]*m", "", path.read_text(errors="replace"))
    if re.search(r"falling back to disk loading|Weight cache unusable|WeightCacheKey mismatch|"
                 r"Cannot (?:query|watch)(?: the)? weight cache daemon|Weight cache daemon at .* exited|"
                 r"Daemon GPU .* != engine GPU|weight cache daemon rank\(s\) exited", text, re.I):
        raise ValueError(f"{path.name}: weight cache error or disk fallback")
    return text


def mappings(log):
    rows = [line for line in log.splitlines() if "tensors from the weight cache daemon" in line]
    ranks = {}
    for row in rows:
        match = re.search(r"\bWorker_TP([01]) pid=([1-9]\d*)\).*?Mapped ([1-9]\d*) tensors "
                          r"from the weight cache daemon via zero-copy sharing", row)
        if (not match or match[1] in ranks or row.count("Worker_TP") != 1
                or row.count("Mapped ") != 1):
            raise ValueError("invalid or duplicate TP mapping")
        ranks[match[1]] = dict(pid=int(match[2]), tensors=int(match[3]))
    if len({r["pid"] for r in ranks.values()}) != 2:
        raise ValueError("missing independent TP0 and TP1 mappings")
    return ranks


def option(command, name):
    if command.count(name) != 1 or command[-1] == name:
        raise ValueError(f"missing or duplicate {name}")
    return command[command.index(name) + 1]


def verify_daemon(path, daemon, directory):
    log = clean_log(path)
    if "Exception ignored in atexit callback:" in log:
        raise ValueError("preload daemon cleanup was interrupted")
    ready = [line for line in log.splitlines() if "Weight cache daemon READY:" in line]
    if (len(ready) != 1 or not ready[0].startswith(f"(MainProcess pid={daemon['pid']}) ")
            or not re.search(r"serving 2 daemon\(s\) in " + re.escape(directory) + r"(?: =+)?$", ready[0])):
        raise ValueError("wrong preload daemon process or socket directory")
    # Core logs the first export once per rank. Several tensors can share
    # storage, so these counts need not equal the client's manifest size.
    sent = re.findall(r"Weight cache target daemon rank (\d+) sent ([1-9]\d*) storages ", log)
    if sorted(rank for rank, _ in sent) != ["0", "1"]:
        raise ValueError("missing per-rank daemon export")
    return log


def client_mappings(path, client, directory, model):
    """Bind a stopped client's zero-copy rows to the actual API and engine startup."""
    log = clean_log(path)
    command, shutdown = client["command"], client["shutdown"]
    if (type(client["exit_code"]) is not int or client["exit_code"] != 0
            or type(shutdown["returncode"]) is not int or shutdown["returncode"] != 0
            or shutdown["escalation"] is not None or shutdown["nanobind_leak"] is not False
            or shutdown["device_fault"] is not False):
        raise ValueError("unclean IPC client shutdown")
    options = _startup(log)
    expected = dict(model_tag=model, model=model, served_model_name=[client["model"]],
                    tensor_parallel_size=2, dtype="bfloat16", host=HOST, load_format="ipc_cache",
                    model_loader_extra_config=dict(socket_dir=directory, fallback=False),
                    max_num_seqs=64)
    owners = re.findall(r"^\(APIServer pid=(\d+)\).*?\[startup\.py:\d+\] non-default args:", log, re.M)
    if (owners != [str(client["pid"])] or option(command, "--host") != HOST
            or option(command, "--port") != str(options.get("port", 8000))
            or option(command, "--max-num-seqs") != str(expected["max_num_seqs"])
            or any(options.get(key) != value for key, value in expected.items())
            or options["model_loader_extra_config"]["fallback"] is not False):
        raise ValueError("IPC startup does not match client command")
    engines = [line for line in log.splitlines() if "Initializing a V1 LLM engine" in line]
    if len(engines) != 1:
        raise ValueError("expected one IPC engine")
    version = re.search(r"Initializing a V1 LLM engine \(v([^)]+)\) with config: ", engines[0])
    if not version:
        raise ValueError("missing IPC engine version")
    check_versions({"vllm": version[1]}, require_plugin=False)
    config = engines[0][version.end():]
    if (not config.startswith(f"model={model!r}, ")
            or any(config.count(f", {field}, ") != 1 for field in (
                "dtype=torch.bfloat16", "load_format=ipc_cache", "tensor_parallel_size=2",
                f"served_model_name={client['model']}"))):
        raise ValueError("IPC engine configuration mismatch")
    return mappings(log)


def socket_snapshot(log, paths):
    bindings = re.findall(r"Weight cache target daemon rank (\d+) serving on (\S+)", log)
    if (sorted(bindings) != [(str(i), path) for i, path in enumerate(paths)]
            or "Weight cache daemon READY: node 0/1 serving 2 daemon(s)" not in log):
        raise ValueError("missing READY or wrong daemon rank to socket mapping")
    result = []
    for path in map(Path, paths):
        if path.is_symlink() or not path.is_socket():
            raise ValueError(f"missing daemon socket {path.name}")
        info = path.stat()
        result.append((info.st_dev, info.st_ino, info.st_ctime_ns))
    return result


def health(port):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"http://{HOST}:{port}/health", timeout=3) as reply:
        if reply.status != 200:
            raise OSError(f"unhealthy service on {port}")


def _stop_daemon(proc):
    # Core 0.36 forwards TERM to every target and waits for outstanding
    # copy leases (300 s + 30 s). Signalling the group first can interrupt
    # torch.library cleanup with a second SystemExit in each child.
    if proc.poll() is not None:
        terminate_owned_group(proc)
        return
    try:
        proc.terminate()
        proc.wait(timeout=360)
        if os.name == "posix":
            deadline = time.monotonic() + 5
            while True:
                try:
                    os.killpg(proc.pid, 0)
                except ProcessLookupError:
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError("preload daemon left a surviving process group")
                time.sleep(0.05)
    except BaseException:
        terminate_owned_group(proc)
        raise


@contextmanager
def owned_daemon(command, env, out, record):
    record["command"] = command
    with out.open("x") as log:
        proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        record["pid"] = proc.pid
        try:
            yield proc
            if proc.poll() is not None:
                raise RuntimeError(f"{out.name}: unexpected exit {proc.returncode}")
        finally:
            try:
                _stop_daemon(proc)
            finally:
                record["exit_code"] = proc.returncode
        if proc.returncode not in (0, -signal.SIGTERM, 128 + signal.SIGTERM):
            raise RuntimeError(f"{out.name}: shutdown failed ({proc.returncode})")


@contextmanager
def owned_client(command, env, out, record):
    record["command"] = command
    server = suite.OwnedServer(command, out, env, inherit_env=False)
    try:
        with server:
            record["pid"] = server.process.pid
            yield server
    finally:
        if server.process is not None:
            record.update(exit_code=server.process.returncode, shutdown=server.shutdown)


def run(args, directory, report):
    env = environment(args.devices)
    if not (args.model / "config.json").is_file():
        raise ValueError(f"local model config.json required under {args.model}")
    report["executable"] = suite.serve_entrypoint()
    report["packages"] = suite.runtime_packages()
    check_versions(report["packages"], require_plugin=False)
    table = subprocess.run(["rocm-smi"], capture_output=True, text=True, timeout=30, check=True)
    report["devices"] = check_devices(table.stdout, args.devices)
    arches, paths = placement(env, directory)
    report.update(architectures=arches, sockets=paths, daemon={}, clients=[])
    suite.check_placement(args.model, env, 2, arches=arches)
    common = [str(args.model), "-tp", "2", "--dtype", "bfloat16", "--max-model-len", "4096"]
    port, *ports = free_ports(3)
    daemon_log = args.out / "daemon.log"
    command = ["vllm", "preload", "--model", *common, "--weight-cache-socket-dir", directory,
               "--weight-cache-health-host", HOST, "--weight-cache-health-port", str(port)]
    started = time.monotonic()
    with owned_daemon(command, env, daemon_log, report["daemon"]) as daemon:
        while True:
            if daemon.poll() is not None or time.monotonic() - started >= args.timeout:
                raise RuntimeError("daemon exited or timed out before READY")
            try:
                health(port)
                if "Weight cache daemon READY:" in clean_log(daemon_log):
                    break
            except OSError:
                pass
            time.sleep(1)
        snapshot = socket_snapshot(clean_log(daemon_log), paths)
        report["daemon"].update(ready_s=round(time.monotonic() - started, 3), identities=snapshot)

        def check_daemon():
            health(port)
            if daemon.poll() is not None or socket_snapshot(clean_log(daemon_log), paths) != snapshot:
                raise RuntimeError("daemon exited or socket identity changed")

        for index, client_port in enumerate(ports, 1):
            name = f"ipc-{Path(directory).name}-{index}"
            base = f"http://{HOST}:{client_port}"
            log = args.out / f"client{index}.log"
            client = dict(model=name)
            report["clients"].append(client)
            command = ["vllm", "serve", *common, "--served-model-name", name,
                       "--host", HOST, "--port", str(client_port), "--max-num-seqs", "64",
                       "--kv-cache-memory-bytes", "1073741824", "--cudagraph-metrics",
                       "--load-format", "ipc_cache", "--model-loader-extra-config",
                       json.dumps({"socket_dir": directory, "fallback": False})]
            started = time.monotonic()
            with owned_client(command, env, log, client) as server:
                suite.wait_ready(server, base, name, args.timeout)
                client["ready_s"] = round(time.monotonic() - started, 3)
                check_daemon()
                health(client_port)
                response = suite.chat(base, name, "What is 2 + 2? Answer with the number only.")
                if response.get("model") != name or not suite.arithmetic_answer_ok(response):
                    raise ValueError(f"{name}: incorrect model or arithmetic response")
                client["answer"] = suite.completion_text(response)
                check_daemon()
            client["ranks"] = client_mappings(log, client, directory, report["model"])
            check_daemon()
            print(f"{name}: {client['ranks']}, answer={client['answer']}", flush=True)
        verify_reuse(*report["clients"])
    verify_daemon(daemon_log, report["daemon"], directory)
    if any(Path(p).exists() for p in paths):
        raise RuntimeError("daemon left a socket after shutdown")


def verify_reuse(first, second):
    if first["answer"] != second["answer"]:
        raise ValueError("answers differ between IPC clients")
    if {v["pid"] for v in first["ranks"].values()} & {v["pid"] for v in second["ranks"].values()}:
        raise ValueError("reused worker PID across IPC clients")
    for rank in ("0", "1"):
        if first["ranks"][rank]["tensors"] != second["ranks"][rank]["tensors"]:
            raise ValueError(f"TP{rank} mapped tensor counts differ")


def socket_root():
    """Honor CI scratch space if the complete Linux socket name fits."""
    root = tempfile.gettempdir()
    suffix = "/pcXXXXXXXX/vllm_weight_cache_" + "0" * 32 + ".sock"
    return root if len(os.fsencode(root + suffix)) < 108 else "/tmp"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", required=True, help="two reserved physical HCU IDs")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", type=Path)
    source.add_argument("--model-root", type=Path, default=suite.LOCAL_MODEL_ROOT)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=1500, help="per-process startup seconds")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()) or args.timeout < 1:
        parser.error("require an empty output directory and positive timeout")
    if args.model is None:
        args.model = suite.transfer_checkpoint(args.model_root)
    report = dict(verdict="FAIL", tp=2, model=str(args.model))
    try:
        # Core adds a per-device digest to the AF_UNIX socket path.
        with tempfile.TemporaryDirectory(prefix="pc", dir=socket_root()) as directory:
            run(args, directory, report)
        report["verdict"] = "PASS"
    except (Exception, KeyboardInterrupt) as error:
        report["error"] = str(error) or type(error).__name__
    finally:
        write_json(args.out / "summary.json", report)
    print(report["verdict"], report.get("error", ""))
    return int(report["verdict"] != "PASS")


if __name__ == "__main__":
    install_sigterm_handler()
    raise SystemExit(main())
