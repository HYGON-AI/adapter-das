# SPDX-License-Identifier: Apache-2.0
"""Two reserved HCUs, independent Mooncake PD and CPU Store round trips."""
import argparse
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback
import urllib.request

from tools import vllm_model_suite as suite
from tools.hcu_ci_preflight import _ids
from tools.vllm_mooncake_store_probe import run as store_probe

HOST = "127.0.0.1"


def free_ports(count):
    with ExitStack() as stack:
        sockets = [stack.enter_context(socket.socket()) for _ in range(count)]
        for client in sockets:
            client.bind((HOST, 0))
        return [client.getsockname()[1] for client in sockets]


@contextmanager
def service(log, command, env):
    if tuple(command[:5]) == suite.MODULE_SERVE:
        # The phase already removed inherited store settings. Keep them out
        # and give each engine the same teardown checks as standalone serve.
        with suite.OwnedServer(command, log, env, inherit_env=False) as server:
            yield server.process
        return
    with log.open("x") as output:
        proc = subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            yield proc
        finally:
            # Only signal the isolated process group started for this phase.
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=60)
            except ProcessLookupError:
                proc.wait()
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def ready(proc, port, *, http=True, timeout=900):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"service on port {port} exited with {proc.returncode}")
        try:
            if http:
                with urllib.request.urlopen(f"http://{HOST}:{port}/health", timeout=2):
                    return
            with socket.create_connection((HOST, port), timeout=2):
                return
        except OSError:
            time.sleep(1)
    raise TimeoutError(f"service on port {port} never became ready")


def _visibility(mask):
    return dict(HIP_VISIBLE_DEVICES=mask, CUDA_VISIBLE_DEVICES=mask)


def _check_placement(args, report):
    # Probe in launch order: producer/consumer for PD, writer/reader for Store.
    env = _visibility(",".join(args.devices))
    if "HCU_GPU_IDS" in os.environ and not set(args.devices).issubset(_ids(os.environ["HCU_GPU_IDS"])):
        raise ValueError("--devices outside HCU_GPU_IDS reservation")
    for key, mask in env.items():
        if os.environ.get(key, mask) != mask:
            raise ValueError(f"{key} must match --devices in order")
    for key in ("ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        if key in os.environ:
            raise ValueError(f"cannot safely remap {key}")
    arches = suite._device_arches(env)
    report["architectures"] = arches
    if len(arches) != len(args.devices) or not all(arches):
        raise ValueError(f"expected two visible HCUs, found {arches}")
    report["fp8_weights"] = suite.check_placement(
        Path(args.model), env, len(args.devices), arches=arches)


def phase(args, mode):
    directory = args.out / mode
    directory.mkdir()
    first, second, bootstrap, proxy = free_ports(4)
    env = dict(os.environ)
    for key in ("HCU_ADAPTER_HOST", "VLLM_PLUGINS", "MOONCAKE_CONFIG_PATH"):
        env.pop(key, None)
    env["NO_PROXY"] = HOST
    with ExitStack() as stack:
        def start(name, command, **extra):
            child = dict(env, **extra)
            suite.isolate_service_path(child)
            return stack.enter_context(service(directory / f"{name}.log", command, child))

        if mode == "store":
            master = start("master", ["mooncake_master", f"--rpc_address={HOST}",
                           f"--rpc_port={bootstrap}", f"--metrics_host={HOST}",
                           f"--metrics_port={proxy}", "--rpc_thread_num=4"])
            ready(master, bootstrap, http=False, timeout=30)
            config = directory / "store.json"
            config.write_text(json.dumps(dict(mode="embedded", metadata_server="P2PHANDSHAKE",
                master_server_address=f"{HOST}:{bootstrap}", global_segment_size="2GB",
                local_buffer_size="512MB", protocol="rdma", device_name=args.device,
                enable_offload=False)))
            env["MOONCAKE_CONFIG_PATH"] = str(config.resolve())
        else:
            env["VLLM_HOST_IP"] = HOST

        processes = []
        for idx, (port, card) in enumerate(zip((first, second), args.devices)):
            extra = _visibility(card)
            if mode == "store":
                kv = dict(kv_connector="MooncakeStoreConnector", kv_role="kv_both")
            else:
                if idx == 0:
                    extra["VLLM_MOONCAKE_BOOTSTRAP_PORT"] = str(bootstrap)
                kv = dict(kv_connector="MooncakeConnector",
                          kv_role=("kv_producer", "kv_consumer")[idx],
                          kv_connector_extra_config=dict(device_name=args.device))
            # -P keeps python -m from prepending the checkout while preserving
            # the controller's interpreter, working directory and relative paths.
            command = [*suite.MODULE_SERVE, args.model,
                       "--host", HOST, "--port", str(port), "--max-model-len", "4096",
                       "--max-num-seqs", "8", "--kv-cache-memory-bytes", "2147483648",
                       "--kv-transfer-config", json.dumps(kv)]
            processes.append((start(f"engine-{idx}", command, **extra), port))
        for proc, port in processes:
            ready(proc, port)
        if mode == "store":
            return store_probe(args.model, first, second)
        path = args.upstream / "examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py"
        process = start("proxy", [sys.executable, "-u", str(path), "--host", HOST,
                        "--port", str(proxy), "--prefill", f"http://{HOST}:{first}",
                        str(bootstrap), "--decode", f"http://{HOST}:{second}"])
        ready(process, proxy, http=False, timeout=90)
        result = subprocess.run([sys.executable, "-m", "tools.vllm_mooncake_probe",
            "--prefill", str(first), "--decode", str(second), "--proxy", str(proxy),
            "--direct-decode-reference", "--model", args.model],
            check=True, text=True, stdout=subprocess.PIPE, timeout=420, env=env)
        receipt = json.loads(result.stdout.strip().splitlines()[-1])
        return dict(receipt, verdict="PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", required=True)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model")
    source.add_argument("--model-root", type=Path, default=suite.LOCAL_MODEL_ROOT)
    parser.add_argument("--device", default="", help="Mooncake RDMA device (auto if omitted)")
    args = parser.parse_args()
    if args.model is None:
        args.model = str(suite.transfer_checkpoint(args.model_root))
    try:
        args.devices = _ids(args.devices)
    except ValueError as exc:
        parser.error(str(exc))
    if len(args.devices) != 2:
        parser.error("two distinct reserved HCU IDs required")
    args.out.mkdir(exist_ok=True)
    items = {}
    report = dict(model=args.model, devices=list(map(int, args.devices)), items=items)
    try:
        _check_placement(args, report)
    except Exception as exc:
        traceback.print_exc()
        report["placement_error"] = str(exc)
    for mode in ("pd", "store"):
        try:
            if "placement_error" in report:
                receipt = dict(verdict="FAIL", reason=report["placement_error"])
            else:
                receipt = phase(args, mode)
        except Exception as exc:
            traceback.print_exc()
            receipt = dict(verdict="FAIL", reason=str(exc))
        items[mode] = receipt["verdict"]
        (args.out / f"{mode}.json").write_text(json.dumps(receipt, indent=2))
        print(mode, items[mode], flush=True)
    passed = all(value == "PASS" for value in items.values())
    report["verdict"] = "PASS" if passed else "FAIL"
    (args.out / "summary.json").write_text(json.dumps(report))
    return int(not passed)


def terminate(signum, _frame):
    # ExitStack releases our engines, proxy and master on CI cancellation.
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    raise SystemExit(main())
