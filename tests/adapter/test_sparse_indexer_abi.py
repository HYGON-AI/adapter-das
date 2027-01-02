"""Both inspected Core contracts remain usable by all indexer owners."""

import inspect

import pytest
import torch

from hcu_adapter.features.dsa.sparse_indexer_abi import (
    DEFAULTS, PARAMETERS, require_indexer_abi, require_paged_abi, require_prefill_abi,
)
from hcu_adapter.kernels import vllm_paged_mqa_triton as paged


def _decode_logits_workspace(rows, width):
    return torch.empty(rows, width)


@pytest.mark.parametrize("setting,master,disabled,expected", [
    (None, True, False, False), ("aiter", True, False, False),
    ("deepgemm", True, False, True), ("deepgemm", False, False, False),
    ("deepgemm", True, True, False),
])
def test_normal_decode_requires_an_explicit_enabled_provider(
        monkeypatch, setting, master, disabled, expected):
    from hcu_adapter.bridges import vllm_paged_mqa as bridge
    from hcu_adapter.kernels.vllm_paged_mqa_dtk import try_decode

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", str(int(master)))
    monkeypatch.setattr(bridge, "op_disabled", lambda op: op == bridge.OP and disabled)
    ops = {bridge.OP: setting} if setting else {}
    monkeypatch.setattr(bridge.hcu_config, "load", lambda: {"ops": ops})
    assert bridge.resolve_decode_scorer() is (try_decode if expected else None)


@pytest.mark.parametrize("supported", [True, False])
def test_normal_decode_native_fallback_only_when_declined(supported):
    from hcu_adapter.features.dsa.hy4_sparse_indexer import make_paged

    calls = []
    q = torch.empty(2, 4, 32, 128)
    w = torch.empty(8, 32)
    output = torch.empty(8, 64)

    def scorer(*args):
        calls.append("dtk")
        assert args[0] is q and args[2] is w
        return output if supported else None

    def core(*args, cache_layout):
        calls.append(cache_layout)
        return output

    invoke = make_paged(core, scorer=scorer)
    assert invoke((q, None), None, w, None, None, None, 64) is output
    assert calls == (["dtk"] if supported else ["dtk", "NORMAL"])


@pytest.mark.parametrize("steps", [1, 2, 4])
@pytest.mark.parametrize("per_row", [False, True])
@pytest.mark.parametrize("layout", ["NORMAL", "SHUFFLE"])
def test_paged_decode_uses_one_workspace_and_whole_request_tiles(
        monkeypatch, steps, per_row, layout):
    batch, width = 7, 11
    # Two requests plus a partial one fit. Never split a speculative group.
    monkeypatch.setattr(paged, "_MAX_LOGIT_ELEMENTS", (2 * steps + steps // 2) * width)
    allocated, chunks = [], []

    def allocate(rows, cols):
        allocated.append((rows, cols))
        return torch.full((rows, cols), -1.)

    monkeypatch.setitem(globals(), "_decode_logits_workspace", allocate)

    def provider(query, cache, weights, lengths, table, cols, *, cache_layout):
        assert cache_layout == layout and cache is kv
        rows = query.shape[0] * steps
        chunks.append(rows)
        scores = _decode_logits_workspace(rows, cols)
        assert rows * cols <= paged._MAX_LOGIT_ELEMENTS
        scores.copy_((query.reshape(-1) + weights + lengths.expand(-1, steps).reshape(-1)
                      + table[:, 0].repeat_interleave(steps))[:, None])
        return scores

    q = torch.arange(batch * steps).view(batch, steps, 1, 1)
    kv = object()
    weights = torch.arange(batch * steps) * 10
    table = torch.arange(batch * 2).view(batch, 2)
    lengths = torch.arange(batch * steps if per_row else batch)
    out = paged.paged_decode(provider, q, kv, weights, lengths, table, width,
                             cache_layout=layout)
    assert chunks == [2 * steps] * 3 + [steps]
    assert allocated == [(batch * steps, width)]
    assert _decode_logits_workspace is allocate
    expected = (11 * q.flatten() + lengths.repeat_interleave(1 if per_row else steps)
                + table[:, 0].repeat_interleave(steps))
    assert torch.equal(out, expected[:, None].expand_as(out))


@pytest.mark.parametrize("batch, steps, launches", [(2048, 1, 1), (4096, 1, 2),
                                                   (513, 4, 2), (1025, 4, 3)])
def test_paged_decode_signed_offset_boundary(monkeypatch, batch, steps, launches):
    width = 1 << 20
    calls = []
    monkeypatch.setitem(globals(), "_decode_logits_workspace",
                        lambda rows, cols: torch.empty(rows, cols, device="meta"))

    def provider(q, kv, weights, lengths, table, cols):
        rows = q.shape[0] * steps
        assert rows * cols - 1 <= torch.iinfo(torch.int32).max
        calls.append(rows)
        return _decode_logits_workspace(rows, cols)

    q = torch.empty(batch, steps, 1, 1, device="meta")
    result = paged.paged_decode(provider, q, None, q.flatten(), q.flatten(), q, width)
    assert result.shape == (batch * steps, width)
    assert len(calls) == launches and sum(calls) == batch * steps


def test_paged_decode_rejects_unsafe_abi_before_launch(monkeypatch):
    monkeypatch.setattr(paged, "_MAX_LOGIT_ELEMENTS", 64)
    q = torch.empty(2, 2, 1, 1)
    args = (lambda *args: pytest.fail("unsafe launch"), q, None, None)
    with pytest.raises(ValueError, match="single paged"):
        paged.paged_decode(*args, None, None, 33)
    with pytest.raises(ValueError, match="context length"):
        paged.paged_decode(*args, torch.empty(3), None, 32)
    with pytest.raises(RuntimeError, match="anchor changed"):
        paged.paged_decode(*args, torch.empty(2), None, 32)


def core_function(provider=False):
    signature = inspect.Signature([
        inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD,
                          default=DEFAULTS.get(name, inspect.Parameter.empty))
        for name in PARAMETERS
    ] + ([inspect.Parameter('prefill_logits_provider',
                            inspect.Parameter.POSITIONAL_OR_KEYWORD, default='')]
         if provider else []))

    def function():
        pass

    function.__signature__ = signature
    return function


@pytest.mark.parametrize('provider', [False, True])
def test_known_core_contracts(provider):
    function = core_function(provider)
    require_indexer_abi(function)
    if provider:
        require_indexer_abi(function, require_provider=True)
    else:
        with pytest.raises(RuntimeError, match='explicit Core'):
            require_indexer_abi(function, require_provider=True)


@pytest.mark.parametrize('change', ['unknown', 'default', 'kind', 'required'])
def test_uninspected_signatures_fail_closed(change):
    function = core_function(True)
    parameters = list(inspect.signature(function).parameters.values())
    if change == 'unknown':
        parameters[-1] = parameters[-1].replace(name='another_provider')
    elif change == 'default':
        parameters[-1] = parameters[-1].replace(default=None)
    elif change == 'required':
        parameters[0] = parameters[0].replace(kind=inspect.Parameter.POSITIONAL_ONLY)
    else:
        parameters[-1] = parameters[-1].replace(kind=inspect.Parameter.KEYWORD_ONLY)
    function.__signature__ = inspect.Signature(parameters)
    with pytest.raises(RuntimeError, match='ABI changed'):
        require_indexer_abi(function)


@pytest.mark.parametrize('provider', [False, True])
def test_prefill_scorer_accepts_only_known_keyword_extension(provider):
    def scorer(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke):
        pass

    signature = inspect.signature(scorer)
    if provider:
        scorer.__signature__ = signature.replace(parameters=[
            *signature.parameters.values(),
            inspect.Parameter('provider_path', inspect.Parameter.KEYWORD_ONLY, default=''),
        ])
    require_prefill_abi(scorer)
    scorer.__signature__ = signature.replace(parameters=[
        *signature.parameters.values(),
        inspect.Parameter('provider_path', inspect.Parameter.KEYWORD_ONLY, default=None),
    ])
    with pytest.raises(RuntimeError, match='prefill ABI changed'):
        require_prefill_abi(scorer)


@pytest.mark.parametrize('layout', [False, True])
def test_paged_scorer_accepts_only_known_layout_extension(layout):
    def scorer(q_fp8, kv_cache_fp8, weights, context_lens, block_tables, max_model_len):
        pass

    signature = inspect.signature(scorer)
    if layout:
        scorer.__signature__ = signature.replace(parameters=[
            *signature.parameters.values(),
            inspect.Parameter('cache_layout', inspect.Parameter.KEYWORD_ONLY, default='NORMAL'),
        ])
    require_paged_abi(scorer)
    scorer.__signature__ = signature.replace(parameters=[
        *signature.parameters.values(),
        inspect.Parameter('cache_layout', inspect.Parameter.KEYWORD_ONLY, default='SHUFFLE'),
    ])
    with pytest.raises(RuntimeError, match='paged scorer ABI changed'):
        require_paged_abi(scorer)


def test_v036_local_glm_admission_cannot_enable_unverified_parallel_defaults():
    function = core_function()
    params = list(inspect.signature(function).parameters.values())
    additions = dict(use_pcp=False, pcp_shard_decode_requests=False,
                     cache_layout=None, dcp_rank=0, dcp_world_size=1, cp_interleave=1)
    params.extend(inspect.Parameter(key, inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                    default=value) for key, value in additions.items())
    function.__signature__ = inspect.Signature(params)
    require_indexer_abi(function, allow_parallel_defaults=True)
    with pytest.raises(RuntimeError, match="ABI changed"):
        require_indexer_abi(function)
    params[-2] = params[-2].replace(default=2)
    function.__signature__ = inspect.Signature(params)
    with pytest.raises(RuntimeError, match="ABI changed"):
        require_indexer_abi(function, allow_parallel_defaults=True)
