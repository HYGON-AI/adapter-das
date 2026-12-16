import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch


@pytest.fixture
def bridge(monkeypatch):
    source = Path(__file__).resolve().parents[2] / "hcu_adapter/bridges/vllm_m3_aiter.py"
    specification = importlib.util.spec_from_file_location("m3_routes_under_test", source)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    calls = []
    vendor = ModuleType("aiter.moe")
    vendor.get_aiter_moe_config = lambda *args, **kwargs: (
        True, SimpleNamespace(solution_type="triton", need_shuffle=False)
    )

    def execute(hidden, first, second, weights, routes, configuration, **kwargs):
        for row in routes:
            assert row.unique().numel() == row.numel()
        mapping = kwargs["expert_map"]
        assert mapping.numel() == kwargs["global_num_experts"]
        assert mapping[:first.shape[0]].tolist() == list(range(first.shape[0]))
        assert (mapping[first.shape[0]:] == -1).all()
        assert (weights[mapping[routes.long()] < 0] == 0).all()
        calls.append((hidden, weights, routes, mapping))
        return hidden.clone()

    vendor.aiter_moe = execute
    monkeypatch.setitem(sys.modules, "aiter.moe", vendor)

    def register(*args, **kwargs):
        def decorate(function):
            function.register_fake = lambda fake: fake
            return function
        return decorate

    monkeypatch.setattr(torch.library, "custom_op", register)
    module.prepare()
    return module, calls


@pytest.mark.parametrize("sentinel", [False, True])
def test_nonlocal_routes_do_not_collide_with_live_local_zero(bridge, sentinel):
    module, calls = bridge
    mapping = torch.tensor([-1, 0, -1, 1] + ([-1] if sentinel else []))
    routes = torch.tensor([[1, 0, 3, -1]], dtype=torch.int32)
    original = routes.clone()
    hidden = torch.ones(1, 4)
    first = torch.ones(2, 8, 4)
    second = torch.ones(2, 4, 4)
    module._OP(hidden, first, second, torch.ones(1, 4), routes, mapping, 4)
    _, weights, normalized, _ = calls[0]
    assert normalized.tolist() == [[0, 3, 1, 5]]
    assert weights.tolist() == [[1.0, 0.0, 1.0, 0.0]]
    assert torch.equal(routes, original)


def test_all_nonlocal_routes_have_distinct_masked_ids_and_zero_input(bridge):
    module, calls = bridge
    module._OP(
        torch.ones(1, 4), torch.ones(2, 8, 4), torch.ones(2, 4, 4),
        torch.ones(1, 2), torch.tensor([[0, 2]], dtype=torch.int32),
        torch.tensor([-1, 0, -1, 1]), 4,
    )
    hidden, weights, routes, _ = calls[0]
    assert routes.tolist() == [[2, 3]]
    assert hidden.count_nonzero() == 0
    assert weights.count_nonzero() == 0


def test_local_padding_does_not_alias_expert_zero(bridge):
    module, calls = bridge
    module._OP(
        torch.ones(1, 4), torch.ones(2, 8, 4), torch.ones(2, 4, 4),
        torch.ones(1, 2), torch.tensor([[0, -1]], dtype=torch.int32), None, 2,
    )
    assert calls[0][2].tolist() == [[0, 3]]
    assert calls[0][1].tolist() == [[1.0, 0.0]]


def test_ep_without_canonical_map_fails_closed(bridge):
    module, calls = bridge
    with pytest.raises(ValueError, match="explicit expert map"):
        module._OP(
            torch.ones(1, 4), torch.ones(2, 8, 4), torch.ones(2, 4, 4),
            torch.ones(1, 2), torch.tensor([[0, 1]], dtype=torch.int32), None, 4,
        )
    assert not calls
