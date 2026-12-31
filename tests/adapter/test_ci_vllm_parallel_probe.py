# SPDX-License-Identifier: Apache-2.0
import hashlib
import io
import json
from unittest.mock import MagicMock
from urllib.response import addinfourl

import pytest

from tools import vllm_parallel_probe as probe
from tools import vllm_metric_window as metrics
from tools.vllm_parallel_profile import check_layerwise_startup


def startup(**args):
    base = dict(model="m", speculative_config=dict(method="mtp", num_speculative_tokens=3),
                cudagraph_metrics=True)
    return "[startup.py:96] non-default args: " + repr({**base, **args}) + "\n"


ROUND = "a" * 32


def access(target, method="GET"):
    return f'INFO:     127.0.0.1:43122 - "{method} {target} HTTP/1.1" 200 OK\n'


def marker(phase, data, run=ROUND):
    return access(f"/v1/models?hcu_metric={phase}.{run}.{hashlib.sha256(data).hexdigest()}")


def post(i):
    return access(f"/v1/chat/completions?hcu_probe={ROUND}.{i}", "POST")


@pytest.mark.parametrize("host,side", [(None, None), ("10.0.0.12", None), ("fd00::12", None),
                                       ("10.0.0.12", "prefill"), (None, "decode")])
def test_capture_and_replay_use_log_markers(monkeypatch, tmp_path, host, side):
    log = tmp_path / "server.log"
    log.write_text("startup\n")
    out = tmp_path / "window"
    args = ["--server-log", str(log), "--out", str(out)]
    base = "http://127.0.0.1:8000"
    if host:
        args.extend(["--host", host, "--port", "28681"])
        base = f"http://[{host}]:28681" if ":" in host else f"http://{host}:28681"
    local = MagicMock()
    local.__enter__.return_value.getsockname.return_value = (host, 12345)
    monkeypatch.setattr(metrics.socket, "socket", MagicMock(return_value=local))
    samples = iter([b"before\n", b"after\n", b"before\n"])

    class Response:
        status = 200

        def open(self, url, timeout):
            assert url.startswith(base + "/")
            self.url = url
            return self

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def geturl(self):
            return self.url

        def read(self):
            if self.url.endswith("/metrics"):
                return next(samples)
            target = self.url.removeprefix(base)
            log.write_text(log.read_text() + access(target) + "later message\n")
            return b"{}"

    monkeypatch.setattr(metrics.urllib.request, "build_opener", lambda *handlers: Response())
    options = []
    if side:
        from tools import vllm_mooncake_probe

        boot = "12345678-1234-4321-bbbb-123456789abc"
        monkeypatch.setattr(metrics, "_BOOT_ID", tmp_path / "boot_id")
        metrics._BOOT_ID.write_text(boot)
        options = ["--rdma-side", side, "--rdma-device", "mlx5_2"]
        if side == "prefill":
            options += ["--rdma-port", "2"]
        port = 2 if side == "prefill" else 1
        counter = "port_xmit_data" if side == "prefill" else "port_rcv_data"
        raw = iter([901, 1002])

        def read_counter(path):
            assert path.as_posix() == f"/sys/class/infiniband/mlx5_2/ports/{port}/counters/{counter}"
            return next(raw) * 4

        monkeypatch.setattr(vllm_mooncake_probe, "read_rdma_bytes", read_counter)
    metrics.main(["before", *args, "--round", ROUND, *options])
    assert (out / "eval.endpoint").read_text() == base
    # Reject even a switch to another local listener sharing the access log.
    for option in (["--port", "28682"], ["--host", "127.0.0.2"]):
        with pytest.raises(ValueError, match="endpoint"):
            metrics.main(["after", *args, *option])
    log.write_text(log.read_text() + post(0))
    metrics.main(["after", *args])
    if host:
        local.__enter__.return_value.connect.assert_called_with((host, 28681))
    start = (out / "evalgraph.before").read_text()
    end = (out / "evalgraph.after").read_text()
    first, last = (out / "eval.before").read_bytes(), (out / "eval.after").read_bytes()
    if side:
        assert boot.encode() not in first + last
        a, b = metrics.rdma_pair(first, last, ROUND)
        assert (a.side, a.device, a.port, a.raw, b.raw) == (side, "mlx5_2", port, 901, 1002)
        assert first.endswith(b"\nbefore\n") and last.endswith(b"\nafter\n")
    else:
        assert (first, last) == (b"before\n", b"after\n")
    assert start == "startup\n" + marker("before", first)
    assert end == start + "later message\n" + post(0) + marker("after", last)
    assert metrics.verify_pair(start, end, first, last) == ROUND
    with pytest.raises(ValueError, match="new directory"):
        metrics.main(["before", *args])
    # Reusing a round on the same service must not accept a previously
    # logged response, even when the next scrape would be byte-identical.
    with pytest.raises(ValueError, match="round"):
        metrics.snapshot(base, log, "before", ROUND)


@pytest.mark.parametrize("phase,options", [
    ("before", ["--rdma-side", "decode"]),
    ("before", ["--rdma-device", "mlx5_1"]),
    ("before", ["--rdma-port", "2"]),
    ("before", ["--rdma-side", "decode", "--rdma-device", "mlx5_1", "--rdma-port", "0"]),
    ("after", ["--rdma-side", "decode", "--rdma-device", "mlx5_1"]),
])
def test_rdma_options_only_on_before(tmp_path, phase, options):
    with pytest.raises(SystemExit):
        metrics.main([phase, "--server-log", "unused", "--out", str(tmp_path), *options])


@pytest.mark.parametrize("base", [
    "http://example.org:8000", "http://127.0.0.1:8000/path", "file:///metrics",
    "http://user@127.0.0.1:8000", "http://127.0.0.1:0", "http://127.0.0.1:65536",
    "http://0.0.0.0:8000", "http://255.255.255.255:8000", "http://224.0.0.1:8000",
    "http://[::]:8000", "http://[ff02::1]:8000", "http://[fe80::1%eth0]:8000",
    "http://192.0.2.1:8000",
])
def test_metric_endpoint_rejects_nonlocal_and_unsafe_inputs(monkeypatch, tmp_path, base):
    sock = MagicMock()
    sock.__enter__.return_value.getsockname.return_value = ("10.0.0.12", 12345)
    monkeypatch.setattr(metrics.socket, "socket", lambda *args: sock)
    monkeypatch.setattr(metrics.urllib.request, "build_opener", lambda *args: pytest.fail("unsafe URL"))
    with pytest.raises(ValueError):
        metrics.snapshot(base, tmp_path / "unused", "before", ROUND)


def test_metric_redirect_never_contacts_second_endpoint(monkeypatch, tmp_path):
    log = tmp_path / "server.log"
    log.write_text("startup\n")
    urls = []

    def redirect(self, req):
        urls.append(req.full_url)
        assert len(urls) == 1
        response = addinfourl(io.BytesIO(), {"location": "http://127.0.0.1:9000/"}, req.full_url, 302)
        response.msg = "Found"
        return response

    monkeypatch.setattr(metrics.urllib.request.HTTPHandler, "http_open", redirect)
    with pytest.raises(ValueError, match="redirect"):
        metrics.snapshot("http://127.0.0.1:8000", log, "before", ROUND)
    assert urls == ["http://127.0.0.1:8000/metrics"]


def test_colored_probe_access_still_requires_one_endpoint():
    prefix = post(51) + post(52) + marker("before", b"a")
    rows = "".join(post(i) for i in range(4))
    rows = rows.replace("POST ", "\x1b[1mPOST ").replace('1.1" 200', '1.1\x1b[0m" \x1b[32m200\x1b[0m')
    probe._check_requests(prefix, rows, ROUND, 1)
    pid = "(APIServer pid=99) "
    start = pid + marker("before", b"a")
    with pytest.raises(ValueError, match="frontend"):
        metrics.verify_pair(start, start + rows + pid + marker("after", b"b"), b"a", b"b")


@pytest.mark.parametrize("fault", [
    "reused", "missing", "cross-round", "wrong-source", "mixed-pid", "duplicate",
    "redirect", "foreign-metrics", "restarted", "graph-after", "foreign-port",
])
def test_reject_mixed_metric_windows(fault):
    first, last = marker("before", b"start"), marker("after", b"end")
    request = post(0)
    if fault == "foreign-port":
        with pytest.raises(ValueError, match="port"):
            probe._check_port(startup(port=8100), 8000)
        return
    if fault == "reused":
        first *= 2
    if fault == "missing":
        first = "no access record\n"
    if fault == "cross-round":
        last = last.replace(ROUND, "b" * 32)
    if fault == "wrong-source":
        request = 'method=POST uri="/v1/chat/completions" status=200\n'
    if fault == "mixed-pid":
        request = "(APIServer pid=43) " + request
    if fault == "duplicate":
        last *= 2
    if fault == "redirect":
        last = last.replace("200 OK", "307 Temporary Redirect")
    if fault == "foreign-metrics":
        first = marker("before", b"other")
    if fault == "restarted":
        request = startup() + request
    if fault == "graph-after":
        last += "**CUDAGraph Stats:**\n"
    with pytest.raises(ValueError):
        metrics.verify_pair(first, first + request + last, b"start", b"end")


@pytest.mark.parametrize("layout,axis,backend,manager,engines", [
    ("tp", "tensor_parallel_size", None, None, 1),
    ("pcp", "prefill_context_parallel_size", "deepep_high_throughput", "DeepEPHT", 1),
    ("dp", "data_parallel_size", "deepep_low_latency", "DeepEPLL", 8),
    ("ifb", "data_parallel_size", "allgather_reducescatter", "AgRs", 8),
])
def test_independent_layouts(layout, axis, backend, manager, engines):
    kw = {axis: 8}
    line = ""
    if backend:
        kw.update(enable_expert_parallel=True, all2all_backend=backend)
        line = f"Using {manager}All2AllManager all2all manager.\n"
        with pytest.raises(ValueError, match="manager"):
            probe.check_layout(startup(**kw), "m", layout, 8, 3)
    log = startup(**kw) + line
    assert probe.check_layout(log, "m", layout, 8, 3) == engines
    for extra in (dict(pipeline_parallel_size=2), dict(enforce_eager=True),
                  dict(kv_transfer_config={"kv_role": "kv_producer"}),
                  dict(enable_expert_parallel=not bool(backend)),
                  dict(speculative_config={"method": "mtp", "num_speculative_tokens": 1})):
        with pytest.raises(ValueError):
            probe.check_layout(startup(**{**kw, **extra}) + line, "m", layout, 8, 3)
    with pytest.raises(ValueError, match="one vLLM"):
        probe.check_layout(log + log, "m", layout, 8, 3)


def test_colored_late_pcp_override_cannot_lower_the_graph_requirement():
    before = "Graph capturing finished in 7 secs\n"
    delta = "Overriding cudagraph_mode to \x1b[90mPIECEWISE\x1b[0m.\n"
    with pytest.raises(ValueError, match="late PCP"):
        probe.resolve_graph_mode(before, before + delta, "pcp", 2)


@pytest.mark.parametrize("backend", [None, "auto", "allgather_reducescatter"])
def test_ifb_requires_resolved_manager_independent_of_moe(backend):
    options = dict(data_parallel_size=4, enable_expert_parallel=True)
    if backend is not None:
        options["all2all_backend"] = backend
    agrs = "Using AgRsAll2AllManager all2all manager.\n"
    ll = "Using DeepEPLLAll2AllManager all2all manager.\n"
    for moe in ("auto", "deep_gemm"):
        log = startup(**options, moe_backend=moe)
        assert probe.check_layout(log + agrs * 2, "m", "ifb", 4, 3) == 4
        for wrong in ("", ll, agrs + ll):
            with pytest.raises(ValueError, match="manager"):
                probe.check_layout(log + wrong, "m", "ifb", 4, 3)
        with pytest.raises(ValueError, match="manager"):
            probe.check_layout(log + agrs, "m", "dp", 4, 3)
        with pytest.raises(ValueError, match="manager"):
            probe.resolve_graph_mode(log + agrs, log + agrs + ll, "ifb", 4)


@pytest.mark.parametrize("backend", ["deepep_low_latency", "deepep_auto", "deepep_high_throughput"])
def test_ifb_rejects_explicit_deepep_even_with_agrs_log(backend):
    log = startup(data_parallel_size=8, enable_expert_parallel=True, all2all_backend=backend)
    with pytest.raises(ValueError, match="manager"):
        probe.check_layout(log + "Using AgRsAll2AllManager all2all manager.\n", "m", "ifb", 8, 3)


def test_replay_binds_graph_window_to_same_server(monkeypatch, tmp_path):
    samples = {"before": b"metrics before\n", "after": b"metrics after\n"}
    log = (startup(tensor_parallel_size=8)
           + "(MainProcess pid=42) INFO 12-28 01:30:13 [frontend_selection.py:266] "
           "Frontend selection: frontend=python mode=forced\nINFO:     Started server process [42]\n"
           + post(51) + post(52) + marker("before", samples["before"]))
    (tmp_path / "checkpoint.json").write_text(json.dumps(probe.log_checkpoint(log)))
    path = tmp_path / "answers.json"

    def rows(indices):
        return [dict(index=i, output=probe.log_checkpoint(str(316782 + i)), finish="stop",
                     prompt_tokens=10 + i, completion_tokens=12) for i in indices]

    logger = "(APIServer pid=42) INFO 12-27 23:48:52 [cuda_graph.py:122] "
    table = "".join(logger + line + "\n" for line in (
        "- Mode: FULL_AND_PIECEWISE", "**CUDAGraph Stats:**",
        "| 8 | 8 | 0 | FULL | 20 |", "| 10 | 16 | 6 | PIECEWISE | 2 |"))
    measured_log = log + table + "".join(post(i) for i in range(4)) + marker("after", samples["after"])
    for key, value in samples.items():
        (tmp_path / key).write_bytes(value)
    answers = dict(checkpoint=probe.log_checkpoint(log), end=probe.log_checkpoint(measured_log),
                   port=8000, metric_round=ROUND,
                   metrics_sha256={k: hashlib.sha256(v).hexdigest() for k, v in samples.items()},
                   warmup=rows([51, 52]),
                   measured=rows(range(4)))
    path.write_text(json.dumps(answers))
    calls = []
    monkeypatch.setattr(probe, "inspect_speculative", lambda paths, **kw: calls.append(kw) or {})
    windows = []

    def capture(text, *, previous_log, expected_mode):
        windows.append((previous_log, text))
        return {"verdict": "PASS"}

    monkeypatch.setattr(probe, "graph_evidence", capture)
    report = probe.verify(measured_log + "later dispatch", tmp_path, "m", "tp", 8, 3)
    assert windows == [(log, measured_log)]
    assert report["requests"] == 4 and report["longest_prompt"] == 13
    assert calls[0]["require_all_draft_positions"] and calls[0]["require_active_decode_engines"]
    # Hashing an unrelated /metrics response at capture time is internally
    # consistent. Only the access records from the actual endpoint expose it.
    foreign = b"another valid service\n"
    (tmp_path / "after").write_bytes(foreign)
    path.write_text(json.dumps(dict(answers, metrics_sha256=dict(
        answers["metrics_sha256"], after=hashlib.sha256(foreign).hexdigest()))))
    with pytest.raises(ValueError, match="metric"):
        probe.verify(measured_log, tmp_path, "m", "tp", 8, 3)
    (tmp_path / "after").write_bytes(samples["after"])
    for bad in (measured_log.replace(post(2), post(0)), measured_log.replace(post(1), ""),
                measured_log.replace("APIServer pid=42", "APIServer pid=43"),
                measured_log.replace(post(3), post(3).replace(ROUND, "b" * 32)),
                measured_log + access("/v1/completions", "POST")):
        path.write_text(json.dumps(dict(answers, end=probe.log_checkpoint(bad))))
        with pytest.raises(ValueError):
            probe.verify(bad, tmp_path, "m", "tp", 8, 3)
    path.write_text(json.dumps(dict(answers, port=9001)))
    with pytest.raises(ValueError, match="port"):
        probe.verify(measured_log, tmp_path, "m", "tp", 8, 3)
    path.write_text(json.dumps(answers))
    for name, data in samples.items():
        (tmp_path / name).write_bytes(data.replace(b"\n", b"\r\n"))
        with pytest.raises(ValueError, match="metric"):
            probe.verify(measured_log, tmp_path, "m", "tp", 8, 3)
        (tmp_path / name).write_bytes(data)
    path.write_text(json.dumps({k: v for k, v in answers.items() if k != "metrics_sha256"}))
    with pytest.raises(ValueError, match="metric"):
        probe.verify(measured_log, tmp_path, "m", "tp", 8, 3)
    path.write_text(json.dumps(answers))
    for changed in (log, log + "dispAtch", log + "dispatc"):
        with pytest.raises(ValueError, match="changed"):
            probe.verify(changed, tmp_path, "m", "tp", 8, 3)
    with pytest.raises(ValueError, match="changed"):
        probe.verify("new\n" + log, tmp_path, "m", "tp", 8, 3)
    for bad in (dict(answers, checkpoint=probe.log_checkpoint("other")), dict(answers, warmup=[]),
                {k: v for k, v in answers.items() if k != "end"},
                dict(answers, end=probe.log_checkpoint(log)), dict(answers, end={"length": True}),
                dict(answers, measured=rows([0, 1, 2, 2])),
                dict(answers, measured=[dict(a, finish="length") for a in rows(range(4))]),
                dict(answers, measured=[dict(a, prompt_tokens=True) for a in rows(range(4))])):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            probe.verify(measured_log, tmp_path, "m", "tp", 8, 3)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        probe.verify(measured_log, tmp_path, "m", "tp", 8, 3)
    path.write_text(json.dumps(answers))
    monkeypatch.setattr(probe, "graph_evidence", lambda *a, **kw: {"verdict": "FAIL"})
    with pytest.raises(ValueError, match="dispatch"):
        probe.verify(measured_log, tmp_path, "m", "tp", 8, 3)


@pytest.mark.parametrize("missing_metrics", [False, True])
def test_wrong_dp_answer_keeps_evidence_and_fails_replay(monkeypatch, tmp_path, missing_metrics):
    def reply(base, route, body, timeout):
        i = body["seed"] - 42
        answer = "wrong" if i in (14, 52) else f" {316782 + i}\n"
        message = dict(content=answer, reasoning="private trace")
        return dict(model="m", choices=[dict(finish_reason="stop", message=message)],
                    usage=dict(prompt_tokens=100, completion_tokens=13))

    def snapshot(base, path, phase, run):
        if phase == "after":
            if missing_metrics:
                raise TimeoutError("final metrics")
            log.write_text("prefix dispatch")
        return b"metrics", log.read_text()

    log = tmp_path / "log"
    prefix = startup(data_parallel_size=8)
    log.write_text(prefix)
    monkeypatch.setattr(probe, "http_json", reply)
    monkeypatch.setattr(probe.time, "sleep", lambda _: None)
    monkeypatch.setattr(probe, "snapshot", snapshot)
    if missing_metrics:
        with pytest.raises(TimeoutError, match="final metrics"):
            probe.measure("http://127.0.0.1:8000", log, tmp_path, "m", 8)
        answers = json.loads((tmp_path / "answers.json").read_text())
        assert len(answers["measured"]) == 24 and "end" not in answers
        with pytest.raises(ValueError, match="boundaries"):
            probe.verify("prefix dispatch", tmp_path, "m", "dp", 8, 3)
        return
    probe.measure("http://127.0.0.1:8000", log, tmp_path, "m", 8)
    raw = (tmp_path / "answers.json").read_text()
    assert json.loads(raw)["end"] == probe.log_checkpoint("prefix dispatch")
    assert json.loads(raw)["metrics_sha256"] == {
        name: hashlib.sha256(b"metrics").hexdigest() for name in ("before", "after")
    }
    assert not any(value in raw for value in ("wrong", "private trace", '"316782"'))
    assert len(json.loads(raw)["measured"]) == 24
    for name in ("before", "after"):
        assert (tmp_path / name).read_bytes() == b"metrics"
    with pytest.raises(ValueError, match=r"probes \[52, 14\]"):
        probe._verify_answers(json.loads(raw), probe.log_checkpoint(prefix), 8)


@pytest.mark.parametrize("side,axis,rank,backend,manager,role", [
    ("prefill", "prefill_context_parallel_size", "PCP", "deepep_high_throughput", "DeepEPHT", "kv_producer"),
    ("decode", "data_parallel_size", "DP", "deepep_low_latency", "DeepEPLL", "kv_consumer"),
])
def test_layerwise_mtp_requires_all_workers_and_correct_role(side, axis, rank, backend, manager, role):
    extra = dict(device_name="hca0", transfer_mode="layerwise")
    config = (f"KVTransferConfig(kv_connector='MooncakeConnector', kv_role='{role}', "
              f"kv_connector_extra_config={extra!r}, kv_connector_module_path=None)")
    log = startup(**{axis: 2}, enable_expert_parallel=True, all2all_backend=backend,
                  kv_transfer_config="fixture").replace("'fixture'", config)
    log += f"Using {manager}All2AllManager all2all manager.\n"
    log += "".join(f"(Worker_{rank}{i}_EP{i} pid={10+i}) INFO [mooncake_connector.py:2419] "
                   f"Initializing Mooncake Transfer Engine worker id{i}\n" for i in range(2))
    assert check_layerwise_startup(log, "m", side, 2, 3, "hca0") == (1 if side == "prefill" else 2)
    with pytest.raises(ValueError):
        probe.check_layout(log, "m", rank.lower(), 2, 3)
    module = "kv_connector_module_path=None"
    for old, new in [(role, "kv_both"), (backend, "auto"), (manager, "Other"),
                     ("layerwise", "request"), ("hca0", "hca1"), ("Worker_", "Worker_TP"),
                     ("_EP1", "_EP0"), ("MooncakeConnector", "MultiConnector"),
                     ("KVTransferConfig(", "untrusted("), ("module_path=None", "module_path='x'"),
                     (module, "kv_connector_module_path=fn()"), (module, "**opts"),
                     (module, f"kv_role='{role}'")]:
        assert old in log
        with pytest.raises(ValueError):
            check_layerwise_startup(log.replace(old, new), "m", side, 2, 3, "hca0")
    with pytest.raises(ValueError):
        check_layerwise_startup(log.rsplit("\n", 2)[0], "m", side, 2, 3, "hca0")


@pytest.mark.parametrize("failed", [51, 1, "before"])
def test_timeout_saves_other_receipts_and_rejects_replay(monkeypatch, tmp_path, failed):
    log = tmp_path / "log"
    prefix = startup(tensor_parallel_size=8)
    log.write_text(prefix)
    calls = []

    def reply(base, route, body, timeout):
        i = body["seed"] - 42
        calls.append(i)
        if i == failed:
            raise TimeoutError("private request details")
        return dict(model="m", choices=[dict(finish_reason="stop", message=dict(content=str(316782 + i)))],
                    usage=dict(prompt_tokens=10, completion_tokens=2))

    def snapshot(base, path, phase, run):
        if failed == "before":
            raise TimeoutError("initial metrics")
        if phase == "after":
            log.write_text(prefix + "dispatch")
            return b"end", log.read_text()
        return b"start", log.read_text()

    monkeypatch.setattr(probe, "http_json", reply)
    monkeypatch.setattr(probe.time, "sleep", lambda _: None)
    monkeypatch.setattr(probe, "snapshot", snapshot)
    if failed == "before":
        with pytest.raises(TimeoutError, match="initial metrics"):
            probe.measure("http://127.0.0.1:8000", log, tmp_path, "m", 1)
        answers = json.loads((tmp_path / "answers.json").read_text())
        assert [row["index"] for row in answers["warmup"]] == [51, 52]
        assert sorted(calls) == [51, 52] and not answers.get("measured")
        assert "end" not in answers and not (tmp_path / "checkpoint.json").exists()
        return
    probe.measure("http://127.0.0.1:8000", log, tmp_path, "m", 1)
    raw = (tmp_path / "answers.json").read_text()
    answers = json.loads(raw)
    assert "private" not in raw and sorted(calls) == [0, 1, 2, 3, 51, 52]
    rows = answers["warmup"] + answers["measured"]
    assert [row["index"] for row in rows] == [51, 52, 0, 1, 2, 3]
    for row in rows:
        i = row["index"]
        if i == failed:
            assert row == {"index": i, "error": "TimeoutError"}
        else:
            assert row["output"] == probe.log_checkpoint(str(316782 + i))
    assert answers["end"] == probe.log_checkpoint(prefix + "dispatch")
    assert answers["metrics_sha256"] == {k: hashlib.sha256(v).hexdigest()
                                         for k, v in (("before", b"start"), ("after", b"end"))}
    with pytest.raises(ValueError, match="answer receipt"):
        probe.verify(log.read_text(), tmp_path, "m", "tp", 8, 3)
    # Even apparently complete evidence cannot rehabilitate an errored request.
    row = next(row for row in rows if row["index"] == failed)
    row.update(finish="stop", output=probe.log_checkpoint(str(316782 + failed)),
               prompt_tokens=10, completion_tokens=2)
    with pytest.raises(ValueError, match="answer receipt"):
        probe._verify_answers(answers, probe.log_checkpoint(prefix), 1)
