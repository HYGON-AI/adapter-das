# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for real TP2 preload reuse evidence and owned-process cleanup."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import vllm_preload_reuse as probe


def mapped(rank, pid, count=436):
    return (f"(Worker_TP{rank} pid={pid}) INFO [ipc_weight_cache_loader.py:188] "
            f"Mapped {count} tensors from the weight cache daemon via zero-copy sharing\n")


@pytest.mark.parametrize("rows", [
    "", mapped(0, 10), mapped(0, 10) * 2, mapped(0, 10) + mapped(1, 10),
    mapped(0, 10) + mapped(1, 11, 0), mapped(0, 10) + mapped(2, 11),
    mapped(0, 10) + mapped(1, 11) + mapped(0, 12),
    "(Worker_TP1 pid=90) " + mapped(0, 10) + mapped(1, 11),
    (mapped(0, 10) + mapped(1, 11)).replace("zero-copy sharing", "copy"),
])
def test_missing_duplicate_or_unrelated_mappings_fail(rows):
    with pytest.raises(ValueError):
        probe.mappings(rows)


@pytest.mark.parametrize("error", [
    "WeightCacheKey mismatch on fields: ['tp_rank']",
    "Weight cache unusable (missing); falling back to disk loading",
    "Cannot query weight cache daemon memory", "Cannot watch the weight cache daemon",
    "Weight cache daemon at socket exited. This engine keeps serving",
    "Daemon GPU other != engine GPU local", "Weight cache daemon rank(s) exited during serving",
])
def test_mapped_tensors_do_not_hide_errors(tmp_path, error):
    path = tmp_path / "client.log"
    path.write_text(mapped(0, 10) + mapped(1, 11) + error)
    with pytest.raises(ValueError, match="weight cache error"):
        probe.clean_log(path)


@pytest.mark.parametrize("devices,outer", [
    ("0,0", {}), ("1", {}), ("0,1,2", {}), ("-1,0", {}), ("a,b", {}),
    ("2,3", {"HIP_VISIBLE_DEVICES": "0,1"}), ("2,3", {"CUDA_VISIBLE_DEVICES": "3,2"}),
    ("2,3", {"ROCR_VISIBLE_DEVICES": "2,3"}), ("2,3", {"GPU_DEVICE_ORDINAL": "2,3"}),
    ("2,3", {"HCU_GPU_IDS": "1,2"}),
])
def test_refuse_unreserved_or_ambiguous_devices(devices, outer, monkeypatch):
    for key in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
                "GPU_DEVICE_ORDINAL", "HCU_GPU_IDS"):
        monkeypatch.delenv(key, raising=False)
    for key, value in outer.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(ValueError):
        probe.environment(devices)


@pytest.mark.parametrize("fault", [
    None, "client-timeout", "daemon-exit", "wrong-rank", "socket-replaced", "no-ready",
    "wrong-answer", "unstable", "wrong-alias", "truncated", "reuse-pid", "wrong-count",
    "disk", "socket-left", "unclean-exit",
])
def test_two_serial_clients_one_live_daemon(monkeypatch, tmp_path, fault):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    out = tmp_path / "new"
    paths = [tmp_path / f"{rank}.sock" for rank in range(2)]
    commands, live, events = [], [], []
    for key in ("ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "2,3")
    monkeypatch.setenv("HCU_GPU_IDS", "0,1,2,3")
    monkeypatch.setenv("VLLM_PLUGINS", "other")
    monkeypatch.setenv("HCU_ADAPTER_HOST", "none")
    monkeypatch.setattr(probe.suite, "serve_entrypoint", lambda: "vllm")
    monkeypatch.setattr(probe.suite, "check_placement", lambda *a, **kw: False)
    monkeypatch.setattr(probe, "placement", lambda *_: (["gfx936"] * 2, list(map(str, paths))))
    monkeypatch.setattr(Path, "is_socket", lambda p: p.is_file())
    monkeypatch.setattr(probe, "free_ports", lambda _: (8010, 8011, 8012))
    monkeypatch.setattr(probe, "health", lambda p: events.append(p))
    monkeypatch.setattr(probe.subprocess, "run", lambda *a, **kw: SimpleNamespace(
        stdout="2 0 0 0 0 0% 0%\n3 0 0 0 0 0% 0%"))
    # Permit testing the POSIX-only controller on a CPU-only Windows checkout.
    temporary = probe.tempfile.TemporaryDirectory
    monkeypatch.setattr(probe.tempfile, "TemporaryDirectory", lambda **_: temporary(dir=tmp_path))

    def launch(command, *, env, stdout, stderr, start_new_session):
        assert env["HIP_VISIBLE_DEVICES"] == env["CUDA_VISIBLE_DEVICES"] == "2,3"
        assert "HCU_ADAPTER_HOST" not in env and "VLLM_PLUGINS" not in env
        assert start_new_session and command[command.index("-tp") + 1] == "2"
        index = len(commands)
        commands.append(command)
        proc = SimpleNamespace(pid=100 + index, returncode=None)
        proc.poll = lambda: proc.returncode
        if index == 0:
            assert command[:3] == ["vllm", "preload", "--model"] and "--load-format" not in command
            for rank, path in enumerate(paths):
                path.touch()
                index_in_log = 1 - rank if fault == "wrong-rank" else rank
                print(f"Weight cache target daemon rank {index_in_log} serving on {path}", file=stdout)
            if fault != "no-ready":
                print("Weight cache daemon READY: node 0/1 serving 2 daemon(s)", file=stdout)
            else:
                proc.returncode = 1
        else:
            assert [s.pid for s in live] == [100]
            assert command[:2] == ["vllm", "serve"]
            assert command[command.index("--load-format") + 1] == "ipc_cache"
            directory = commands[0][commands[0].index("--weight-cache-socket-dir") + 1]
            assert json.loads(command[command.index("--model-loader-extra-config") + 1]) == {
                "socket_dir": directory, "fallback": False}
            pid = 10 if fault == "reuse-pid" else 10 * index
            count = 435 if fault == "wrong-count" and index == 2 else 436
            print("\x1b[1m" + mapped(1, pid + 1) + "\x1b[0m" + mapped(0, pid, count), file=stdout)
            if fault == "disk":
                print("falling back to disk loading", file=stdout)
        stdout.flush()
        live.append(proc)
        return proc

    def shutdown(proc, grace):
        assert live.pop() is proc
        proc.returncode = 1 if fault == "unclean-exit" else 0
        if proc.pid == 100 and fault != "socket-left":
            for path in paths:
                path.unlink()

    def ready(*args):
        if fault == "client-timeout":
            raise TimeoutError("startup timeout")

    def chat(base, name, prompt):
        if fault == "daemon-exit":
            live[0].returncode = 1
        if fault == "socket-replaced":
            paths[0].rename(tmp_path / "old.sock")
            paths[0].touch()
        text = "5" if fault == "wrong-answer" else "4"
        if fault == "unstable" and name.endswith("-2"):
            text += "."
        return {"model": "foreign" if fault == "wrong-alias" else name,
                "choices": [{"finish_reason": "length" if fault == "truncated" else "stop",
                             "message": {"content": text}}]}

    monkeypatch.setattr(probe.subprocess, "Popen", launch)
    monkeypatch.setattr(probe, "terminate_owned_group", shutdown)
    monkeypatch.setattr(probe.suite, "wait_ready", ready)
    monkeypatch.setattr(probe.suite, "chat", chat)
    rc = probe.main(["--devices", "2,3", "--model", str(model), "--out", str(out)])
    result = json.loads((out / "summary.json").read_text())
    assert live == [] and os.environ["VLLM_PLUGINS"] == "other"
    assert rc == int(fault is not None)
    if fault:
        assert result["verdict"] == "FAIL" and result["error"]
    else:
        assert len(commands) == 3 and result["verdict"] == "PASS"
        assert [c["answer"] for c in result["clients"]] == ["4", "4"]
        assert events.count(8010) >= 5 and events.count(8011) == events.count(8012) == 1
        assert all(set(c["ranks"]) == {"0", "1"} for c in result["clients"])
