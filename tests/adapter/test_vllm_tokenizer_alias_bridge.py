"""Exercise the real vLLM registry with an offline Hub cache."""

import pytest

from _tokenizer_alias_fixtures import (
    checkpoint as checkpoint,
    hub_checkpoint as hub_checkpoint,
    isolated_patterns as isolated_patterns,
)
from transformers import AutoTokenizer, TokenizersBackend

from hcu_adapter.bridges import vllm_tokenizer_aliases as bridge


@pytest.fixture(autouse=True)
def offline_core(monkeypatch):
    from huggingface_hub import constants

    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("VLLM_USE_MODELSCOPE", "False")


def test_real_core_hub_resolution_preserves_bytelevel_routing(checkpoint, hub_checkpoint):
    from vllm.tokenizers.registry import resolve_tokenizer_args

    cache, snapshot = hub_checkpoint
    assert bridge.install()
    mode, resolved, args, kwargs = resolve_tokenizer_args(
        "hygon/" + checkpoint.name, tokenizer_mode="hf", download_dir=str(cache),
    )
    assert mode == "hf"
    assert str(resolved) == str(snapshot)
    actual = AutoTokenizer.from_pretrained(resolved, *args, local_files_only=True, **kwargs)
    text = "hello world\n中文 café"
    reference = TokenizersBackend.from_pretrained(checkpoint, local_files_only=True)
    expected_ids = reference.encode(text, add_special_tokens=False)
    assert actual.encode(text, add_special_tokens=False) == expected_ids
    assert actual.decode(expected_ids) == text


@pytest.mark.parametrize("source", ["hub", "local"])
def test_real_core_hub_resolution_with_cached_tokenizer(
    checkpoint, hub_checkpoint, source,
):
    from vllm.tokenizers.registry import get_tokenizer

    cache, _ = hub_checkpoint
    name = "hygon/" + checkpoint.name if source == "hub" else str(checkpoint)
    assert bridge.install()
    actual = get_tokenizer(name, tokenizer_mode="hf", download_dir=str(cache))
    reference = TokenizersBackend.from_pretrained(checkpoint, local_files_only=True)
    text = "hello world\n中文 café"
    expected_ids = reference.encode(text, add_special_tokens=False)
    assert actual.encode(text, add_special_tokens=False) == expected_ids
    assert actual.decode(expected_ids) == text
