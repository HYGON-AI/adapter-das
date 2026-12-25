# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SGLang's CPU-only service workers start off the cards when the operator opts in; otherwise nothing changes."""

import contextlib
import json
import multiprocessing
import os
import pathlib
import subprocess
import sys
import types

import pytest

from hcu_adapter.bridges import sglang_cpu_worker as subject

APP = "sglang.srt.entrypoints.http_server:app"


def entry(module, name):
    """A spawn target as far as the classification reads it: a module and a name."""
    return types.SimpleNamespace(__module__=module, __qualname__=name)


def process(target, method="spawn", **kwargs):
    return types.SimpleNamespace(_target=target, _start_method=method, _kwargs=kwargs)


DETOKENIZER = entry("sglang.srt.managers.detokenizer_manager", "run_detokenizer_process")
ROUTER = entry("sglang.srt.managers.multi_tokenizer_mixin", "run_multi_detokenizer_router_process")
CONTROLLER = entry("sglang.srt.managers.data_parallel_controller", "run_data_parallel_controller_process")
HTTP_WORKER = entry("uvicorn._subprocess", "subprocess_started")
PRELAUNCHED = {(0, 0): (11, "reader-0"), (0, 1): (12, "reader-1")}


def opt_in(monkeypatch, value=None):
    """The opt-in as the operator leaves it: unset, or exported."""
    if value is None:
        monkeypatch.delenv(subject.OPT_IN_ENV, raising=False)
    else:
        monkeypatch.setenv(subject.OPT_IN_ENV, value)


def http_server(monkeypatch, is_multimodal=None, process_model="unavailable"):
    """What the parent holds about its model: SGLang 1.0's process model config (`process_model`, a function, or
    "unavailable" when this process published none) and SGLang 0.5's model config on the tokenizer manager."""
    module = types.ModuleType("sglang.srt.entrypoints.http_server")
    if is_multimodal is not None:
        model_config = types.SimpleNamespace(is_multimodal=is_multimodal)
        module._global_state = types.SimpleNamespace(
            tokenizer_manager=types.SimpleNamespace(model_config=model_config)
        )
    monkeypatch.setitem(sys.modules, "sglang.srt.entrypoints.http_server", module)
    runtime_context = types.ModuleType("sglang.srt.runtime_context")
    if process_model == "unavailable":

        def process_model():
            raise ValueError("config namespace 'model' not published")

    runtime_context.process_model_config = process_model
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", runtime_context)


@pytest.mark.parametrize("worker, role", [
    (process(DETOKENIZER), "detokenizer"),
    (process(DETOKENIZER, args=("server", "ports", "ipc://a", 0, False)), "detokenizer"),
    (process(ROUTER, args=(["ipc://a"], "server", "ports")), "detokenizer_router"),
    (process(CONTROLLER, prelaunched_schedulers=PRELAUNCHED), "dp_controller"),
])
def test_cardless_entry_points_are_named(worker, role):
    assert subject.cpu_worker_role(worker) == role


@pytest.mark.parametrize("is_multimodal, role", [(False, "http_worker"), (True, None)])
def test_http_workers_are_named_for_a_text_model_only(monkeypatch, is_multimodal, role):
    http_server(monkeypatch, is_multimodal)
    worker = process(HTTP_WORKER, config=types.SimpleNamespace(app=APP), run=object())
    assert subject.cpu_worker_role(worker) == role


@pytest.mark.parametrize("is_multimodal, role", [(False, "http_worker"), (True, None), (None, None)])
def test_http_workers_follow_the_process_model_config(monkeypatch, is_multimodal, role):
    """SGLang 1.0 with several tokenizer workers: the parent holds a router, not a tokenizer manager with a config."""
    http_server(monkeypatch, process_model=lambda: types.SimpleNamespace(is_multimodal=is_multimodal))
    worker = process(HTTP_WORKER, config=types.SimpleNamespace(app=APP), run=object())
    assert subject.cpu_worker_role(worker) == role


def test_a_readable_process_model_config_decides(monkeypatch):
    http_server(monkeypatch, is_multimodal=True, process_model=lambda: types.SimpleNamespace(is_multimodal=False))
    worker = process(HTTP_WORKER, config=types.SimpleNamespace(app=APP), run=object())
    assert subject.cpu_worker_role(worker) == "http_worker"
    http_server(monkeypatch, is_multimodal=False, process_model=lambda: types.SimpleNamespace(is_multimodal=True))
    assert subject.cpu_worker_role(worker) is None


def test_http_workers_keep_the_cards_when_the_model_is_unknown(monkeypatch):
    http_server(monkeypatch)
    worker = process(HTTP_WORKER, config=types.SimpleNamespace(app=APP))
    assert subject.cpu_worker_role(worker) is None
    monkeypatch.setattr(sys, "modules", {name: value for name, value in sys.modules.items()
                                          if name != "sglang.srt.entrypoints.http_server"})
    assert subject.cpu_worker_role(worker) is None


@pytest.mark.parametrize("other", [
    process(entry("sglang.srt.managers.scheduler", "run_scheduler_process")),
    process(entry("sglang.srt.managers.scheduler", "run_scheduler_process_with_init_pipe")),
    process(CONTROLLER),
    process(CONTROLLER, prelaunched_schedulers=None),
    process(CONTROLLER, prelaunched_schedulers={}),
    process(HTTP_WORKER),
    process(HTTP_WORKER, config=types.SimpleNamespace(app="my_app:app")),
    process(HTTP_WORKER, config=types.SimpleNamespace(app=None)),
    # an application's own entry point that only shares the name
    process(entry("my_app", "run_detokenizer_process")),
    process(entry("sglang.srt.managers.detokenizer_manager", "run_detokenizer_process_custom")),
    process(entry("my_app", "subprocess_started")),
    process(None),
    types.SimpleNamespace(),
])
def test_every_other_process_keeps_the_cards(other):
    assert subject.cpu_worker_role(other) is None


def hint():
    return os.environ.get(subject.HINT_ENV)


@pytest.mark.parametrize("method", ["fork", "forkserver"])
@pytest.mark.parametrize("enabled", ["1", None, "0", "yes"])
def test_nothing_changes_unless_the_operator_opts_in(monkeypatch, enabled, method):
    opt_in(monkeypatch, enabled)
    monkeypatch.delenv(subject.HINT_ENV, raising=False)
    seen = []

    def original(self):
        seen.append((self._start_method, hint()))

    start = subject._wrap_start(original)
    for worker in (process(DETOKENIZER, method), process(CONTROLLER, "spawn", prelaunched_schedulers=PRELAUNCHED)):
        start(worker)
    # a forked or fork-served child runs no sitecustomize: it never gets the hint
    assert seen == [(method, None), ("spawn", None if enabled != "1" else json.dumps(
        {"parent_pid": os.getpid(), "role": "dp_controller"}))]


@pytest.mark.parametrize("failure", [None, "start failed"])
@pytest.mark.parametrize("previous", [None, "outer-hint"])
def test_hint_is_published_only_around_the_start(monkeypatch, failure, previous):
    opt_in(monkeypatch, "1")
    if previous is None:
        monkeypatch.delenv(subject.HINT_ENV, raising=False)
    else:
        monkeypatch.setenv(subject.HINT_ENV, previous)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "4,5")
    seen = []

    def original(self, *args, **kwargs):
        seen.append((hint(), args, kwargs))
        if failure:
            raise RuntimeError(failure)

    start = subject._wrap_start(original)
    assert getattr(start, subject._MARKER) is True
    assert start.__name__ == "original"
    if failure:
        with pytest.raises(RuntimeError, match=failure):
            start(process(DETOKENIZER), 1, flag=True)
    else:
        start(process(DETOKENIZER), 1, flag=True)
    (published, args, kwargs), = seen
    assert json.loads(published) == {"parent_pid": os.getpid(), "role": "detokenizer"}
    assert (args, kwargs) == ((1,), {"flag": True})
    assert hint() == previous
    # the parent keeps its cards: only the child that reads the hint hides them
    assert os.environ["HIP_VISIBLE_DEVICES"] == "4,5"


def test_every_start_runs_under_the_lock(monkeypatch):
    opt_in(monkeypatch, "1")
    monkeypatch.delenv(subject.HINT_ENV, raising=False)
    owned = []

    def original(self):
        owned.append(subject._LOCK._is_owned())

    start = subject._wrap_start(original)
    start(process(CONTROLLER))
    start(process(DETOKENIZER))
    assert owned == [True, True]
    assert not subject._LOCK._is_owned()


def test_nested_starts_restore_the_outer_hint(monkeypatch):
    opt_in(monkeypatch, "1")
    monkeypatch.delenv(subject.HINT_ENV, raising=False)
    seen = []

    def original(self):
        seen.append((hint(), json.loads(hint())["role"]))
        if self._target is DETOKENIZER:
            start(process(ROUTER))

    start = subject._wrap_start(original)
    start(process(DETOKENIZER))
    assert [role for _, role in seen] == ["detokenizer", "detokenizer_router"]
    assert seen[0][0] != seen[1][0]
    assert hint() is None


@pytest.mark.parametrize("argv", [
    ["-c", "from multiprocessing.spawn import spawn_main"], ["-m", "sglang.launch_server"],
])
@pytest.mark.parametrize("value", [None, json.dumps({"parent_pid": 1, "role": "detokenizer"})])
def test_a_process_that_is_not_a_spawn_child_drops_the_hint_and_keeps_the_cards(monkeypatch, argv, value):
    if value is None:
        monkeypatch.delenv(subject.HINT_ENV, raising=False)
    else:
        monkeypatch.setenv(subject.HINT_ENV, value)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "4,5")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    before = dict(os.environ)
    monkeypatch.setattr(sys, "argv", argv)
    assert subject.isolate_inherited_cpu_worker() is False
    after = dict(os.environ)
    after.pop(subject.HINT_ENV, None)
    assert after == {k: v for k, v in before.items() if k != subject.HINT_ENV}
    assert subject.isolate_inherited_cpu_worker() is False


@pytest.mark.parametrize("value", [
    "not json", "[]", '{"parent_pid": 1}', '{"role": "detokenizer"}',
    '{"parent_pid": -1, "role": "detokenizer"}', '{"parent_pid": true, "role": "detokenizer"}',
    '{"parent_pid": "7", "role": "detokenizer"}', '{"parent_pid": 1, "role": "scheduler"}',
    '{"parent_pid": 1, "role": null}',
])
def test_a_malformed_hint_is_dropped_with_a_warning(monkeypatch, caplog, value):
    monkeypatch.setenv(subject.HINT_ENV, value)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "4,5")
    monkeypatch.setattr(sys, "argv", ["-c", "--multiprocessing-fork", "--parent_pid", "1", "--pipe_handle", "3"])
    assert subject.isolate_inherited_cpu_worker() is False
    assert subject.HINT_ENV not in os.environ
    assert os.environ["HIP_VISIBLE_DEVICES"] == "4,5"
    assert [record.getMessage() for record in caplog.records] == [
        "HCU adapter: dropping a malformed CPU-only worker hint"]


def spawn_child(monkeypatch, role="detokenizer"):
    """The environment SGLang's parent leaves for its CPU-only worker and the argv the worker starts with."""
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "4,5")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv(subject.HINT_ENV, json.dumps({"parent_pid": os.getppid(), "role": role}))
    monkeypatch.setattr(sys, "argv", ["-c", "--multiprocessing-fork", "--parent_pid", str(os.getppid()),
                                      "--pipe_handle", "3"])


def test_the_hint_of_another_parent_is_dropped(monkeypatch, caplog):
    spawn_child(monkeypatch)
    monkeypatch.setenv(subject.HINT_ENV, json.dumps({"parent_pid": os.getppid() + 1, "role": "detokenizer"}))
    assert subject.isolate_inherited_cpu_worker() is False
    assert subject.HINT_ENV not in os.environ
    assert os.environ["HIP_VISIBLE_DEVICES"] == "4,5"
    assert caplog.records == []


def test_a_spawn_child_of_the_parent_hides_every_card_once(monkeypatch, caplog):
    spawn_child(monkeypatch, "http_worker")
    with caplog.at_level("INFO", logger="hcu.adapter"):
        assert subject.isolate_inherited_cpu_worker() is True
    assert {name: os.environ[name] for name in subject.HIDDEN_ENV} == subject.HIDDEN_ENV
    # the two visibility variables agree: vLLM's ROCm platform refuses to import when they differ
    assert len(set(subject.HIDDEN_ENV.values())) == 1
    # a narrower visibility set upstream of HIP stays; it cannot bring a card back
    assert os.environ["ROCR_VISIBLE_DEVICES"] == "0,1"
    assert subject.HINT_ENV not in os.environ
    assert [record.getMessage() for record in caplog.records] == [
        "HCU adapter: CPU-only SGLang worker (http_worker): cards hidden, bridges not installed"]
    assert subject.isolate_inherited_cpu_worker() is False


def _carry(report):
    """Target of the real spawn below: write the environment the child started with.

    Consumption needs the spawn command line, which multiprocessing has already
    replaced by the parent's argv when a target runs: sitecustomize, earlier than
    that, is where the worker consumes the hint (test_bootstrap.py runs that step).
    """
    with open(report, "w", encoding="utf-8") as handle:
        json.dump({"hint": os.environ.get(subject.HINT_ENV),
                   "hidden": {name: os.environ.get(name) for name in subject.HIDDEN_ENV}}, handle)


@contextlib.contextmanager
def default_start_method(method):
    """Put the default context on ``method``, as SGLang does; put the previous one back afterwards."""
    previous = multiprocessing.get_start_method(allow_none=True)
    multiprocessing.set_start_method(method, force=True)
    try:
        yield
    finally:
        # a method never set has no public way back: the platform default is what was in force
        platform_default = getattr(multiprocessing.context, "_python_start_method", "spawn")
        multiprocessing.set_start_method(previous or platform_default, force=True)


def test_a_process_of_the_default_context_follows_the_start_method_in_force(monkeypatch):
    """SGLang starts its workers as ``mp.Process`` after ``set_start_method("spawn", force=True)``: no _start_method."""
    opt_in(monkeypatch, "1")
    monkeypatch.delenv(subject.HINT_ENV, raising=False)
    worker = types.SimpleNamespace(_target=DETOKENIZER, _kwargs={})
    assert "_start_method" not in vars(worker)
    seen = []

    def original(self):
        seen.append(hint())

    start = subject._wrap_start(original)
    with default_start_method("spawn"):
        start(worker)
    assert json.loads(seen.pop())["role"] == "detokenizer"
    # a forked or fork-served child runs no sitecustomize: only the answer of the default context matters here
    for method in ("fork", "forkserver"):
        monkeypatch.setattr(multiprocessing, "get_context",
                            lambda: types.SimpleNamespace(get_start_method=lambda: method))
        start(worker)
    assert seen == [None, None]
    assert hint() is None


def _spawn_and_report(tmp_path, monkeypatch, new_process, host=None):
    """Start one real spawn of `new_process` through the wrapper; what its child started with.

    ``host`` is what the parent tells the child it is. None: the child is no host and
    the target sees what the parent handed over. "sglang": as the L1 gate exports it
    (ci/l1_gpu_gate.sh), with the repo's sitecustomize importable -- the child's own
    bootstrap then consumes the hint before the target runs.
    """
    from hcu_adapter.infra import bootstrap

    opt_in(monkeypatch, "1")
    monkeypatch.delenv(subject.HINT_ENV, raising=False)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv(bootstrap.ACTIVE_HOST_ENV, raising=False)
    if host is None:
        monkeypatch.delenv(bootstrap.HOST_ENV, raising=False)
    else:
        monkeypatch.setenv(bootstrap.HOST_ENV, host)
        root = str(pathlib.Path(__file__).resolve().parents[2])
        monkeypatch.setenv("PYTHONPATH", root + os.pathsep + os.environ.get("PYTHONPATH", ""))
    report = tmp_path / "child.json"
    child = new_process(_carry, (str(report),))
    role = subject.cpu_worker_role
    subject.cpu_worker_role = lambda worker: "detokenizer" if worker is child else role(worker)
    try:
        with default_start_method("spawn"):
            subject._wrap_start(multiprocessing.process.BaseProcess.start)(child)
            child.join(120)
    finally:
        subject.cpu_worker_role = role
    assert child.exitcode == 0
    assert hint() is None
    assert not set(subject.HIDDEN_ENV) & set(os.environ)
    return json.loads(report.read_text(encoding="utf-8"))


def test_a_real_spawn_hands_the_hint_to_its_child_only(tmp_path, monkeypatch):
    assert _spawn_and_report(
        tmp_path, monkeypatch, lambda target, args: multiprocessing.get_context("spawn").Process(
            target=target, args=args)) == {
        "hint": json.dumps({"parent_pid": os.getpid(), "role": "detokenizer"}),
        "hidden": {name: None for name in subject.HIDDEN_ENV}}


def test_a_real_spawn_of_the_default_context_hands_the_hint_to_its_child(tmp_path, monkeypatch):
    """SGLang's way: ``mp.Process`` with the default context on spawn (the first server run missed these)."""
    assert _spawn_and_report(
        tmp_path, monkeypatch, lambda target, args: multiprocessing.Process(target=target, args=args)) == {
        "hint": json.dumps({"parent_pid": os.getpid(), "role": "detokenizer"}),
        "hidden": {name: None for name in subject.HIDDEN_ENV}}


def test_a_real_spawn_under_the_gate_leaves_the_worker_off_the_cards(tmp_path, monkeypatch):
    """With the host the L1 gate exports, the child's own bootstrap consumes the hint.

    The two tests above take the host away from the child to see what the parent handed
    over. Under the gate (HCU_ADAPTER_HOST=sglang, 2026-12-18 nightly 50368914466) the
    child is a host: its sitecustomize hides the cards and leaves the bridges out, which
    is the isolation working, not a start that lost the hint.
    """
    assert _spawn_and_report(
        tmp_path, monkeypatch, lambda target, args: multiprocessing.Process(target=target, args=args),
        host="sglang") == {"hint": None, "hidden": dict(subject.HIDDEN_ENV)}


def test_install_patches_nothing_while_the_opt_in_is_off(monkeypatch):
    from multiprocessing.process import BaseProcess

    opt_in(monkeypatch, None)
    registered = []
    monkeypatch.setattr(subject, "_wrap_start", lambda original: registered.append(original))
    subject.install()
    assert registered == []
    assert getattr(BaseProcess.start, subject._MARKER, False) is False


def test_install_wraps_the_spawn_entry_once_when_enabled(monkeypatch):
    from multiprocessing.process import BaseProcess

    import hcu_adapter.infra.registry as registry

    opt_in(monkeypatch, "1")
    original = BaseProcess.start
    registered = []
    try:
        monkeypatch.setattr(registry, "register", lambda *args, **kwargs: registered.append((args, kwargs)))
        subject.install()
        subject.install()
    finally:
        monkeypatch.setattr(BaseProcess, "start", original)
    ((op, function), kwargs), = registered
    assert (op, function) == ("sglang_cpu_worker", subject._cpu_worker_hint)
    assert kwargs["target"] == "multiprocessing.process:BaseProcess.start"
    assert kwargs["mechanism"] == registry.MECH_REBIND
