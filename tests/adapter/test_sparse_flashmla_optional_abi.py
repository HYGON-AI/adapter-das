"""Sparse provider signature contracts; no device qualification."""
import inspect
from types import SimpleNamespace
import pytest
from hcu_adapter.bridges import vllm_sparse_flashmla as bridge
from hcu_adapter.bridges.vllm_sparse_flashmla import _validate_sparse_prefill_abi

OLD = 'q, kv, indices, sm_scale, d_v=512, attn_sink=None, topk_length=None'
EXTRA = (', v=None, *, q_scale=None, k_scale=None, v_scale=None, p_scale=None, '
         'kv_block_indexes=None, block_size=128, causal=False, qo_offset=None, '
         'seqused_k=None, page_table=None, kv_indices=None, cu_seqlens_q=None, cu_seqlens_k=None')


def provider(signature):
    namespace = {}
    exec(f'def forward({signature}):\n    return q, kv, indices, sm_scale, d_v, attn_sink, topk_length\n', namespace)
    return namespace['forward']


@pytest.mark.parametrize('signature', [OLD, OLD + EXTRA])
def test_audited_signatures_keep_original_sparse_call(signature):
    fn = provider(signature)
    _validate_sparse_prefill_abi(fn)
    assert fn(1, 2, 3, .5) == (1, 2, 3, .5, 512, None, None)
    assert fn(1, 2, 3, .5, 512, 'sink', 'length')[-2:] == ('sink', 'length')


@pytest.mark.parametrize('signature', [
    OLD.replace('d_v=512', 'd_v=256'),
    OLD.replace('sm_scale', 'scale'),
    OLD.replace('q, kv', 'q, /, kv'),
    OLD + ', unknown=None',
    OLD + ', **kwargs',
    (OLD + EXTRA).replace('block_size=128', 'block_size=64'),
    (OLD + EXTRA).replace('causal=False', 'causal=True'),
    (OLD + EXTRA).replace('v=None', 'v=1', 1),
    (OLD + EXTRA).replace('q_scale=None', 'q_scale'),
])
def test_drift_is_rejected(signature):
    fn = provider(signature)
    with pytest.raises(ValueError, match='ABI'):
        _validate_sparse_prefill_abi(fn)


def decode_provider(q, k_cache, block_table, cache_seqlens, head_dim_v,
                    tile_scheduler_metadata, is_fp8_kvcache=False, indices=None,
                    softmax_scale=None, attn_sink=None):
    pass


@pytest.mark.parametrize('signature', [OLD, OLD + EXTRA])
def test_native_provider_accepts_audited_optional_extension(monkeypatch, signature):
    vendor = SimpleNamespace(flash_mla_sparse_fwd=provider(signature),
        flash_mla_with_kvcache=decode_provider, get_mla_metadata=lambda: None)
    monkeypatch.setattr(bridge, 'import_module', lambda name: vendor)
    assert bridge._native_provider() is vendor
    assert vendor.flash_mla_sparse_fwd(1, 2, 3, .5) == (1, 2, 3, .5, 512, None, None)


@pytest.mark.parametrize('signature', [
    OLD.replace('q, kv', 'kv, q'),
    OLD + ', *, required_extra',
    OLD + ', unknown=None',
])
def test_native_provider_retains_signature_guards(monkeypatch, signature):
    vendor = SimpleNamespace(flash_mla_sparse_fwd=provider(signature),
        flash_mla_with_kvcache=decode_provider, get_mla_metadata=lambda: None)
    monkeypatch.setattr(bridge, 'import_module', lambda name: vendor)
    with pytest.raises(ValueError, match='ABI'):
        bridge._native_provider()


def test_native_provider_still_validates_decode_abi(monkeypatch):
    vendor = SimpleNamespace(flash_mla_sparse_fwd=provider(OLD + EXTRA),
        flash_mla_with_kvcache=lambda **kwargs: None, get_mla_metadata=lambda: None)
    monkeypatch.setattr(bridge, 'import_module', lambda name: vendor)
    with pytest.raises(ValueError, match='decode ABI'):
        bridge._native_provider()
