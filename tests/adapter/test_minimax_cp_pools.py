from types import SimpleNamespace

import pytest

# The fixture below drives the real sglang v1.0.1 MiniMax hybrid backend. A host
# without it (the CPU job, the Windows baseline box) skips instead of erroring.
pytest.importorskip("sglang.srt.layers.attention.minimax_sparse.hybrid_backend")

from hcu_adapter import prefill_cp
from hcu_adapter.infra import registry


@pytest.fixture
def backend(monkeypatch):
    # sglang v1.0.1 keeps the class in the minimax_sparse package and asks the
    # sparse backend whether dense metadata is needed during __init__.
    from sglang.srt.layers.attention.minimax_sparse.hybrid_backend import MiniMaxHybridAttnBackend

    cls = MiniMaxHybridAttnBackend
    for name in ("token_to_kv_pool", "req_to_token_pool"):
        value = vars(cls).get(name)
        if type(value).__module__ == prefill_cp.__name__:
            monkeypatch.delattr(cls, name)
    monkeypatch.setattr(registry, "_RECORDS", {})
    monkeypatch.setattr(registry, "_BOUND", {})
    patch = getattr(prefill_cp, "_patch_minimax_pools", None)
    if patch is not None:
        patch(SimpleNamespace(MiniMaxHybridAttnBackend=cls))
    dense = SimpleNamespace(
        runner_ids=object(),
        token_to_kv_pool=SimpleNamespace(layer_router=object()),
        req_to_token_pool=object(),
    )
    sparse = SimpleNamespace(skips_unused_dense_metadata=lambda: False)
    result = cls(dense, sparse, [1])
    yield result
    for name in ("token_to_kv_pool", "req_to_token_pool"):
        value = vars(cls).get(name)
        if type(value).__module__ == prefill_cp.__name__:
            delattr(cls, name)


def test_real_forward_context_resolves_hybrid_pools(backend):
    from sglang.srt.model_executor.forward_context import (
        ForwardContext, forward_context, get_kv_layers,
        get_req_to_token_pool, get_token_to_kv_pool,
    )

    with forward_context(ForwardContext(attn_backend=backend)):
        assert get_token_to_kv_pool() is backend.dense.token_to_kv_pool
        assert get_kv_layers() is backend.dense.token_to_kv_pool.layer_router
        assert get_req_to_token_pool() is backend.dense.req_to_token_pool


def test_delegation_tracks_dense_pool_changes(backend):
    backend.dense.token_to_kv_pool = SimpleNamespace(layer_router=object())
    backend.dense.req_to_token_pool = object()
    assert backend.token_to_kv_pool is backend.dense.token_to_kv_pool
    assert backend.req_to_token_pool is backend.dense.req_to_token_pool


def test_upstream_instance_assignments_take_precedence(backend):
    kv, req = object(), object()
    backend.token_to_kv_pool = kv
    backend.req_to_token_pool = req
    assert backend.token_to_kv_pool is kv
    assert backend.req_to_token_pool is req


def test_class_contract_and_repeated_install_are_preserved(backend):
    cls = type(backend)
    kv, req = cls.token_to_kv_pool, cls.req_to_token_pool
    prefill_cp._patch_minimax_pools(SimpleNamespace(MiniMaxHybridAttnBackend=cls))
    assert cls.token_to_kv_pool is kv
    assert cls.req_to_token_pool is req
    sentinel = object()
    class Upstream:
        token_to_kv_pool = sentinel
        req_to_token_pool = sentinel
    prefill_cp._patch_minimax_pools(SimpleNamespace(MiniMaxHybridAttnBackend=Upstream))
    assert Upstream.token_to_kv_pool is sentinel
    assert Upstream.req_to_token_pool is sentinel


def test_registration_failure_does_not_publish(backend, monkeypatch):
    class Missing:
        pass
    def reject(*args, **kwargs):
        raise RuntimeError("registration refused")
    monkeypatch.setattr(registry, "register", reject)
    with pytest.raises(RuntimeError, match="registration refused"):
        prefill_cp._patch_minimax_pools(SimpleNamespace(MiniMaxHybridAttnBackend=Missing))
    assert not hasattr(Missing, "token_to_kv_pool")
    assert not hasattr(Missing, "req_to_token_pool")
