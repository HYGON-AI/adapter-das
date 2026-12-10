import json
import shutil

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import AutoTokenizer, TokenizersBackend
from transformers.models.auto import tokenization_auto

from hcu_adapter.bridges import vllm_tokenizer_aliases as bridge


@pytest.fixture(autouse=True)
def isolated_patterns(monkeypatch):
    import fnmatch

    monkeypatch.setattr(tokenization_auto, "fnmatch", fnmatch)
    monkeypatch.setattr(
        tokenization_auto,
        "MODEL_IDS_TO_TOKENIZERS_BACKEND",
        [pattern for pattern in tokenization_auto.MODEL_IDS_TO_TOKENIZERS_BACKEND
         if pattern not in bridge._ALIASES],
    )


@pytest.fixture
def checkpoint(tmp_path):
    root = tmp_path / "DeepSeek-R1-Distill-Llama-70B-quantized.w8a8"
    root.mkdir()
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE({token: index for index, token in enumerate(alphabet)}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.save(str(root / "tokenizer.json"))
    (root / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (root / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "LlamaTokenizerFast", "add_bos_token": False,
        "add_eos_token": False,
    }))
    return root


@pytest.mark.parametrize("path_kind", [
    "absolute", "basename", "dot-relative", "trailing-slash", "trailing-dot",
    "dot-relative-trailing-dot",
])
@pytest.mark.parametrize("text", [
    "hello world\n中文 café", "def answer():\n    return 42\n", "  two  spaces\tand\n\nlines",
])
def test_mirrored_bytelevel_checkpoint_preserves_ids_and_text(checkpoint, text, path_kind, monkeypatch):
    reference = TokenizersBackend.from_pretrained(checkpoint, local_files_only=True)
    monkeypatch.chdir(checkpoint.parent)
    model_path = {
        "absolute": str(checkpoint), "basename": checkpoint.name,
        "dot-relative": "./" + checkpoint.name,
        "trailing-slash": str(checkpoint) + "/",
        "trailing-dot": str(checkpoint) + "/.",
        "dot-relative-trailing-dot": "./" + checkpoint.name + "/./",
    }[path_kind]
    bridge.install()
    actual = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    expected_ids = reference.encode(text, add_special_tokens=False)
    assert actual.encode(text, add_special_tokens=False) == expected_ids
    assert actual.decode(expected_ids) == text


@pytest.fixture
def hub_checkpoint(checkpoint, tmp_path):
    cache = tmp_path / "hub"
    repository = cache / ("models--hygon--" + checkpoint.name)
    commit = "a" * 40
    snapshot = repository / "snapshots" / commit
    shutil.copytree(checkpoint, snapshot)
    (repository / "refs").mkdir()
    (repository / "refs" / "main").write_text(commit)
    return cache, snapshot


def test_real_offline_hub_cache_preserves_bytelevel_routing(checkpoint, hub_checkpoint):
    from huggingface_hub import snapshot_download

    cache, snapshot = hub_checkpoint
    resolved = snapshot_download(
        "hygon/" + checkpoint.name, cache_dir=str(cache), local_files_only=True,
    )
    assert str(resolved) == str(snapshot)
    bridge.install()
    actual = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
    reference = TokenizersBackend.from_pretrained(checkpoint, local_files_only=True)
    text = "hello world\n中文 café"
    expected_ids = reference.encode(text, add_special_tokens=False)
    assert actual.encode(text, add_special_tokens=False) == expected_ids
    assert actual.decode(expected_ids) == text


def test_real_core_hub_resolution_preserves_bytelevel_routing(checkpoint, hub_checkpoint, monkeypatch):
    from huggingface_hub import constants
    from vllm.tokenizers.registry import resolve_tokenizer_args

    cache, snapshot = hub_checkpoint
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setenv("VLLM_USE_MODELSCOPE", "False")
    bridge.install()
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


def test_install_preserves_loader_identity_and_existing_patterns():
    loader = AutoTokenizer.from_pretrained.__func__
    original = tuple(tokenization_auto.MODEL_IDS_TO_TOKENIZERS_BACKEND)
    assert bridge.install()
    assert not bridge.install()
    assert AutoTokenizer.from_pretrained.__func__ is loader
    assert tuple(tokenization_auto.MODEL_IDS_TO_TOKENIZERS_BACKEND) == original + bridge._ALIASES


def test_aliases_do_not_capture_other_llama_checkpoints():
    import fnmatch

    for name in ("meta-llama/llama-2-7b-hf", "meta-llama/llama-3.1-70b-instruct",
                 "/models/llama-2", "hygon/deepseek-r1-distill-qwen-32b"):
        assert not any(fnmatch.fnmatch(name, alias) for alias in bridge._ALIASES)


@pytest.mark.parametrize("repository,commit", [
    ("models--other--deepseek-r1-distill-llama-70b-quantized.w8a8", "a" * 40),
    ("models--hygon--deepseek-r1-distill-qwen-32b", "a" * 40),
    ("models--hygon--deepseek-r1-distill-llama-70b-quantized.w8a8", "main"),
])
def test_snapshot_identity_does_not_admit_other_repositories(repository, commit):
    name = "/cache/" + repository + "/snapshots/" + commit
    assert not any(bridge._MATCHER.fnmatch(name, pattern) for pattern in bridge._ALIASES)


def test_normalization_does_not_change_upstream_patterns_or_standard_matcher():
    import fnmatch

    original = fnmatch.fnmatch
    bridge.install()
    assert fnmatch.fnmatch is original
    for name in ("deepseek-ai/deepseek-r1-distill-llama-70b", "other/../model/."):
        for pattern in (bridge._UPSTREAM_PATTERN, "other/*", "*/."):
            assert tokenization_auto.fnmatch.fnmatch(name, pattern) == original(name, pattern)
    assert tokenization_auto.fnmatch.fnmatchcase is fnmatch.fnmatchcase


def test_foreign_matcher_is_rejected_before_alias_publication(monkeypatch):
    original = tuple(tokenization_auto.MODEL_IDS_TO_TOKENIZERS_BACKEND)
    monkeypatch.setattr(tokenization_auto, "fnmatch", object())
    with pytest.raises(RuntimeError, match="matcher changed owner"):
        bridge.install()
    assert tuple(tokenization_auto.MODEL_IDS_TO_TOKENIZERS_BACKEND) == original


def test_unrelated_metaspace_tokenizer_keeps_original_class(checkpoint):
    root = checkpoint.rename(checkpoint.with_name("llama-sentencepiece"))
    before = AutoTokenizer.from_pretrained(root, local_files_only=True)
    bridge.install()
    after = AutoTokenizer.from_pretrained(root, local_files_only=True)
    assert type(after) is type(before)
    assert after.backend_tokenizer.to_str() == before.backend_tokenizer.to_str()


def test_remote_tokenizer_still_wins(checkpoint):
    (checkpoint / "custom_tokenizer.py").write_text(
        "from transformers import TokenizersBackend\n"
        "class CustomTokenizer(TokenizersBackend):\n    pass\n"
    )
    config_path = checkpoint / "tokenizer_config.json"
    config = json.loads(config_path.read_text())
    config["auto_map"] = {"AutoTokenizer": [None, "custom_tokenizer.CustomTokenizer"]}
    config_path.write_text(json.dumps(config))
    bridge.install()
    actual = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True, local_files_only=True)
    assert type(actual).__name__ == "CustomTokenizer"


def test_disabled_alias_bridge_does_not_modify_patterns(monkeypatch):
    original = tuple(tokenization_auto.MODEL_IDS_TO_TOKENIZERS_BACKEND)
    monkeypatch.setattr(bridge, "op_disabled", lambda name: True)
    assert not bridge.install()
    assert tuple(tokenization_auto.MODEL_IDS_TO_TOKENIZERS_BACKEND) == original


def test_unknown_allowlist_is_rejected_before_publication(monkeypatch):
    monkeypatch.setattr(tokenization_auto, "MODEL_IDS_TO_TOKENIZERS_BACKEND", [])
    with pytest.raises(RuntimeError, match="allowlist drift"):
        bridge.install()
    assert tokenization_auto.MODEL_IDS_TO_TOKENIZERS_BACKEND == []
