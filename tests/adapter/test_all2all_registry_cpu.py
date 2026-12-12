"""Offline provider publication rejects conflicting owners without a host."""

import pytest

from hcu_adapter.bridges import vllm_all2all as candidate


def test_registration_is_idempotent_and_unknown_backends_remain_unresolved(monkeypatch):
    monkeypatch.setattr(candidate, "_providers", {})
    assert candidate.get_all2all_manager_cls("stock") is None
    candidate.register_all2all_backend("auto", "sample.Provider")
    candidate.register_all2all_backend("auto", "sample.Provider")
    assert candidate.get_all2all_manager_cls("auto") == "sample.Provider"
    with pytest.raises(RuntimeError, match="another owner"):
        candidate.register_all2all_backend("auto", "foreign.Provider")
    assert candidate.get_all2all_manager_cls("auto") == "sample.Provider"


@pytest.mark.parametrize("name,path", [(None, "sample.Provider"), ("", "sample.Provider"),
                                       ("auto", "Provider"), ("auto", "sample:Provider")])
def test_bad_provider_is_rejected(name, path):
    with pytest.raises(ValueError):
        candidate.register_all2all_backend(name, path)


def test_communicator_registration_uses_native_platform_seam(monkeypatch):
    monkeypatch.setattr(candidate, "_providers", {})
    candidate.register_all2all_backend(
        "auto", "sample.Manager", communicator_path="sample.Communicator",
    )
    assert candidate.get_communicator_cls("auto") == "sample.Communicator"
    assert candidate.get_all2all_manager_cls("auto") == "sample.Manager"
    assert candidate.get_communicator_cls("stock") is None
    with pytest.raises(RuntimeError, match="another owner"):
        candidate.register_all2all_backend(
            "auto", "sample.Manager", communicator_path="foreign.Communicator",
        )
