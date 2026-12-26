# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Actual Worker mutation entry points; only loaders/transfer providers are doubled."""

import inspect
from contextlib import ExitStack
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from hcu_adapter import model_load as api
from hcu_adapter.bridges import vllm_model_load as host

pytest.importorskip("vllm")
from vllm import envs
from vllm.config import get_current_vllm_config
from vllm.v1.worker import gpu_worker
from vllm.v1.worker.gpu import model_runner as v2
from hcu_adapter.bridges.vllm_worker import Worker
from test_vllm_post_model_load import config
from test_vllm_bridge import _stub_runtime_owners


@pytest.fixture(autouse=True)
def isolation(monkeypatch):
    _stub_runtime_owners(monkeypatch)
    envs.disable_envs_cache()
    monkeypatch.setattr(api, "_mutation_guards", api._Callbacks())
    monkeypatch.delenv("VLLM_ELASTIC_EP_SCALE_UP_LAUNCH", raising=False)
    yield
    envs.disable_envs_cache()


def worker(monkeypatch, version, events):
    cfg = config()
    result = object.__new__(Worker)
    result.vllm_config = cfg
    result._incomplete_weight_updates = set()
    result._weight_update_kv_cache_loan = ExitStack()
    result._kv_cache_reclaimable = False
    runner_type = v2
    runner = object.__new__(runner_type.GPUModelRunner)
    runner.vllm_config = cfg
    runner.model = torch.nn.Module()
    runner.speculator = None  # No draft checkpoint in this mutation-only fixture.
    runner.reset_lora_state = lambda: events.append("reset-lora")
    runner.reset_encoder_cache = lambda: events.append("reset-encoder")
    runner.reset_mm_cache = lambda: events.append("reset-mm")

    def load(value, model, weights_iterator=None, weights_path=None, is_checkpoint_format=True):
        assert get_current_vllm_config() is cfg
        assert value is cfg and model is runner.model
        cfg.model_config = NS(model=weights_path)  # Simulated provider mutation.
        events.append(("reload", weights_iterator, weights_path, is_checkpoint_format))

    monkeypatch.setattr(runner_type, "reload_weights", load)
    result.model_runner = runner
    result.weight_transfer_engine = NS(
        model=runner.model,
        supports_draft_weight_update=True,
        start_weight_update=lambda: events.append("engine-start"),
        reset_weight_update_target=lambda: events.append("engine-reset"),
    )
    result._weight_update_active = False
    result._weight_update_is_draft = None
    result._set_draft_weight_update_target = lambda: events.append("draft-retarget")
    return result


def invoke(value, operation):
    if operation == "reload":
        return value.reload_weights(iter(()), "/cpu-new-model", False)
    if operation == "target":
        return value.start_weight_update()
    return value.start_draft_weight_update()


def test_target_mutation_method_provenance_and_signatures():
    root = Path(os.environ["VLLM_TARGET_ROOT"])
    for module in (gpu_worker, v2):
        assert Path(inspect.getfile(module)).read_bytes() == (
            root / Path(*module.__name__.split(".")).with_suffix(".py")
        ).read_bytes()
    for name in ("reload_weights", "_start_weight_update"):
        assert inspect.signature(getattr(Worker, name)) == inspect.signature(getattr(gpu_worker.Worker, name))
    assert Worker.start_weight_update is gpu_worker.Worker.start_weight_update
    assert Worker.start_draft_weight_update is gpu_worker.Worker.start_draft_weight_update


@pytest.mark.parametrize("backend", ["ray", "external_launcher", "contract.Executor", None])
def test_mutation_guard_query_rejects_uncovered_resolved_workers(monkeypatch, backend):
    # On a validated gfx93x + vllm-0.33 stack the default mHC mode is
    # aiter, and enabling the vllm env cache runs the runtime-health gate,
    # which then demands mHC activation (MhcCompatibilityError). That seam
    # is not what this file gates -- pin stock to keep the noise out.
    monkeypatch.setenv("HCU_VLLM_MHC", "stock")
    cfg = config(backend)
    assert cfg.parallel_config.worker_cls == host.OFFICIAL_MODEL_LOAD_WORKER
    envs.enable_envs_cache()
    with pytest.raises(api.ModelMutationError, match="does not provide the Adapter load seam"):
        host.require_model_mutation_guard(cfg)


@pytest.mark.parametrize("version", [2])
@pytest.mark.parametrize("operation", ["reload", "target", "draft"])
@pytest.mark.parametrize("refuse", [False, True])
def test_real_worker_guards_before_mutation_or_delegates(monkeypatch, version, operation, refuse):
    # Same mHC/env-cache interaction as above: stock keeps the health gate
    # quiet so the guard-under-test is the only thing that can reject.
    monkeypatch.setenv("HCU_VLLM_MHC", "stock")
    events = []
    value = worker(monkeypatch, version, events)
    original_model_config = value.vllm_config.model_config
    def guard(context):
        assert context.worker is value and context.vllm_config is value.vllm_config
        assert get_current_vllm_config() is value.vllm_config
        assert context.role == ("draft" if operation == "draft" else "target")
        assert context.operation == ("reload_weights" if operation == "reload" else "start_weight_update")
        assert events == []
        events.append("guard")
        if refuse:
            raise ValueError("owned model")
    api.register_model_mutation_guard("cpu-owner", guard)
    envs.enable_envs_cache()  # Serving-time guard must not reuse postload's gate.
    host.require_model_mutation_guard(value.vllm_config)
    if refuse:
        with pytest.raises(api.ModelMutationError, match="cpu-owner.*owned model") as caught:
            invoke(value, operation)
        assert isinstance(caught.value.__cause__, ValueError)
        assert events == ["guard"]
        assert value.vllm_config.model_config is original_model_config
        assert value._weight_update_active is False
        assert value._weight_update_is_draft is None
    else:
        assert invoke(value, operation) is None
        if operation == "reload":
            assert events[1][0] == "reload" and events[1][2:] == ("/cpu-new-model", False)
            assert events[2:] == ["reset-encoder", "reset-mm"]
        else:
            assert events == (["guard", "draft-retarget", "engine-start"] if operation == "draft" else ["guard", "engine-start"])
            assert value._weight_update_active is True
            assert value._weight_update_is_draft is (operation == "draft")


@pytest.mark.parametrize("draft", [False, True])
@pytest.mark.parametrize("failure", [None, "start", "receive", "drain", "validate", "finish"])
def test_worker_weight_session(monkeypatch, draft, failure):
    """Hooks stay bound to the selected model even after Core resets the engine."""
    monkeypatch.setenv("HCU_VLLM_MHC", "stock")
    events = []
    value = worker(monkeypatch, 1, events)
    engine = value.weight_transfer_engine
    target, speculative = engine.model, torch.nn.Module()
    selected = speculative if draft else target
    value.get_draft_model = lambda: speculative
    value._set_draft_weight_update_target = lambda: setattr(engine, "model", speculative)

    def event(name):
        events.append(name)
        if name == failure:
            raise RuntimeError(f"failed {name}")

    def hook(action):
        if action == "start":
            assert engine.model is selected
        event(action)

    def reset():
        events.append("reset")
        engine.model = target

    selected._hcu_ple_weight_update = hook
    if draft:
        target._hcu_ple_weight_update = lambda action: pytest.fail("called target for draft")
    engine.reset_weight_update_target = reset
    engine.update_weights = lambda info: event("receive")
    engine.drain_pending = lambda: event("drain")
    engine.finish_weight_update = lambda: event("finish")

    def transfer():
        invoke(value, "draft" if draft else "target")
        value.update_weights({})
        value.update_weights({})
        value.finish_weight_update()

    if failure:
        with pytest.raises(RuntimeError, match=f"failed {failure}"):
            transfer()
        assert events.count("abort") == events.count("reset") == 1
        assert "end" not in events and not value._weight_update_active
        assert engine.model is target
        failure = None
        events.clear()
    transfer()
    assert events == [
        "engine-start", "start", "receive", "receive", "drain", "validate",
        "finish", "reset", "end",
    ]
    assert engine.model is target and not value._weight_update_active


def test_guard_owners_order_conflict_and_non_none_result():
    calls = []
    first = lambda context: calls.append("a")
    api.register_model_mutation_guard("a", first)
    api.register_model_mutation_guard("a", first)
    api.register_model_mutation_guard("b", lambda context: False)
    with pytest.raises(api.ModelMutationError, match="already registered"):
        api.register_model_mutation_guard("a", lambda context: None)
    with pytest.raises(api.ModelMutationError, match="owner 'b'.*return None"):
        api.dispatch_model_mutation(object(), operation="reload_weights", role="target")
    assert calls == ["a"]


@pytest.mark.parametrize("recursive", [False, True])
def test_mutation_dispatch_rejects_registration_and_recursion(recursive):
    def callback(context):
        if recursive:
            api.dispatch_model_mutation(context.worker, operation="reload_weights", role="target")
        else:
            api.register_model_mutation_guard("late", lambda value: None)
    api.register_model_mutation_guard("owner", callback)
    with pytest.raises(api.ModelMutationError, match="recursive|cannot register during"):
        api.dispatch_model_mutation(object(), operation="reload_weights", role="target")


@pytest.mark.parametrize("async_guard", [False, True])
def test_mutation_guard_requires_synchronous_callback(async_guard):
    async def asynchronous(context): pass
    def generator(context): yield None
    with pytest.raises(TypeError, match="synchronous"):
        api.register_model_mutation_guard("owner", asynchronous if async_guard else generator)


@pytest.mark.parametrize("operation,role", [
    ("reload_weights", "draft"), ("update_weights_from_tensor", "target"),
    ("start_weight_update", "model"),
])
def test_vllm_bridge_retains_exact_mutation_identifier_contract(operation, role):
    with pytest.raises(ValueError, match="unsupported model-mutation operation/role"):
        host.dispatch_model_mutation(object(), operation=operation, role=role)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX fork")
def test_mutation_guards_keep_declarations_and_reset_locks_after_fork():
    import multiprocessing
    api.register_model_mutation_guard("owner", lambda context: None)
    ctx = multiprocessing.get_context("fork")
    reader, writer = ctx.Pipe(False)
    def child():
        try:
            api.dispatch_model_mutation(object(), operation="reload_weights", role="target")
            writer.send(list(api._mutation_guards.callbacks))
        finally:
            writer.close()
    with api._mutation_guards.lock:
        api._mutation_guards.dispatching = True
        process = ctx.Process(target=child)
        process.start()
        api._mutation_guards.dispatching = False
    writer.close()
    try:
        assert reader.poll(15), "inherited mutation lock blocked child"
        assert reader.recv() == ["owner"]
        process.join(5)
        assert process.exitcode == 0
    finally:
        if process.is_alive(): process.terminate()
        process.join(5)
        reader.close()


@pytest.mark.parametrize("operation", ["checkpoint_reload", "kernel_reload", "target", "draft"])
def test_quant_method_preflight_before_worker_writes(monkeypatch, operation):
    events = []
    value = worker(monkeypatch, 2, events)
    draft = torch.nn.Module()
    value.get_draft_model = lambda: draft
    model = draft if operation == "draft" else value.model_runner.get_model()
    layer = torch.nn.Linear(2, 2)
    model.add_module("packed", layer)
    expected = operation if operation.endswith("_reload") else "weight_transfer"

    def reject(module, *, operation):
        assert module is layer and operation == expected
        raise RuntimeError("packed storage")

    layer.quant_method = NS(validate_weight_update=reject)
    before = layer.weight.detach().clone()
    updates = iter([("packed.weight", torch.zeros_like(before))])
    with pytest.raises(RuntimeError, match="packed storage"):
        if operation == "checkpoint_reload":
            value.reload_weights(weights_iterator=updates)
        elif operation == "kernel_reload":
            value.reload_weights(updates, None, False)
        else:
            invoke(value, operation)
    assert not events and not value._weight_update_active
    assert next(updates)[0] == "packed.weight"
    torch.testing.assert_close(layer.weight, before)
