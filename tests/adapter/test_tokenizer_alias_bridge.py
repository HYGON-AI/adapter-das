from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
import json
import shutil
import threading

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import AutoConfig, AutoTokenizer, LlamaConfig, TokenizersBackend
from transformers.models.auto import tokenization_auto

from hcu_adapter.bridges import vllm_tokenizer_aliases as bridge


@pytest.fixture(autouse=True)
def isolated_patterns(monkeypatch):
    import fnmatch

    monkeypatch.setattr(tokenization_auto, "fnmatch", fnmatch)
    original = (bridge._config_loader[0] if bridge._config_loader is not None
                else tokenization_auto.get_tokenizer_config)
    monkeypatch.setattr(tokenization_auto, "get_tokenizer_config", original)
    monkeypatch.setattr(bridge, "_config_loader", None)
    monkeypatch.setattr(bridge, "_tokenizer_checkpoint", ContextVar("test_tokenizer_checkpoint", default=None))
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
    "dot-relative-trailing-dot", "cwd-dot",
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
        "cwd-dot": ".",
    }[path_kind]
    if path_kind == "cwd-dot":
        monkeypatch.chdir(checkpoint)
    bridge.install()
    actual = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    expected_ids = reference.encode(text, add_special_tokens=False)
    assert actual.encode(text, add_special_tokens=False) == expected_ids
    assert actual.decode(expected_ids) == text


@pytest.mark.parametrize("source", ["absolute-parent", "relative-parent", "cwd-parent"])
@pytest.mark.parametrize("explicit_config", [False, True])
@pytest.mark.parametrize("text", [
    "hello world\n中文 café", "def answer():\n    return 42\n", "  two  spaces\tand\n\nlines",
])
def test_local_subfolder_preserves_bytelevel_routing(
    checkpoint, monkeypatch, source, explicit_config, text,
):
    reference = TokenizersBackend.from_pretrained(checkpoint, local_files_only=True)
    monkeypatch.chdir(checkpoint.parent)
    root = {
        "absolute-parent": str(checkpoint.parent),
        "relative-parent": "../" + checkpoint.parent.name,
        "cwd-parent": ".",
    }[source]
    kwargs = {"config": LlamaConfig()} if explicit_config else {}
    bridge.install()
    actual = AutoTokenizer.from_pretrained(
        root, subfolder=checkpoint.name, local_files_only=True, **kwargs,
    )
    expected_ids = reference.encode(text, add_special_tokens=False)
    assert type(actual) is type(reference)
    assert actual.encode(text, add_special_tokens=False) == expected_ids
    assert actual.decode(expected_ids) == text


@pytest.mark.parametrize("source", ["absolute", "cwd-dot"])
@pytest.mark.parametrize("explicit_config", [False, True])
def test_ordinary_subfolder_does_not_inherit_target_identity(
    checkpoint, monkeypatch, source, explicit_config,
):
    child = checkpoint / "ordinary-llama"
    shutil.copytree(checkpoint, child)
    reference = AutoTokenizer.from_pretrained(child, local_files_only=True)
    kwargs = ({"config": AutoConfig.from_pretrained(checkpoint, local_files_only=True)}
              if explicit_config else {})
    monkeypatch.chdir(checkpoint)
    bridge.install()
    actual = AutoTokenizer.from_pretrained(
        str(checkpoint) if source == "absolute" else ".",
        subfolder=child.name, local_files_only=True, **kwargs,
    )
    text = "hello world\n中文 café"
    expected_ids = reference.encode(text, add_special_tokens=False)
    assert type(actual) is type(reference)
    assert actual.encode(text, add_special_tokens=False) == expected_ids
    assert actual.decode(expected_ids) == reference.decode(expected_ids)
    assert actual.padding_side == reference.padding_side
    actual.pad_token = reference.pad_token = "!"
    assert actual(["a", text], padding=True) == reference(["a", text], padding=True)


@pytest.fixture
def hub_checkpoint(checkpoint, tmp_path, request):
    cache = tmp_path / "hub"
    namespace = getattr(request, "param", "hygon")
    repository = cache / ("models--" + namespace + "--" + checkpoint.name)
    commit = "a" * 40
    snapshot = repository / "snapshots" / commit
    shutil.copytree(checkpoint, snapshot)
    (repository / "refs").mkdir()
    (repository / "refs" / "main").write_text(commit)
    return cache, snapshot


@pytest.mark.parametrize("parent_name", ["local-models", "MixedCaseParent"])
@pytest.mark.parametrize("prefix", ["", "./"])
def test_nested_local_checkpoint_preserves_bytelevel_routing(
    checkpoint, monkeypatch, parent_name, prefix,
):
    launch_directory = checkpoint.parent
    parent = launch_directory / parent_name
    parent.mkdir()
    root = checkpoint.rename(parent / checkpoint.name)
    monkeypatch.chdir(launch_directory)
    reference = TokenizersBackend.from_pretrained(root, local_files_only=True)
    bridge.install()
    actual = AutoTokenizer.from_pretrained(
        prefix + parent_name + "/" + root.name, local_files_only=True,
    )
    text = "hello world\n中文 café"
    expected_ids = reference.encode(text, add_special_tokens=False)
    assert actual.encode(text, add_special_tokens=False) == expected_ids
    assert actual.decode(expected_ids) == text


def test_exact_hygon_hub_id_preserves_bytelevel_routing(checkpoint, hub_checkpoint):
    cache, _ = hub_checkpoint
    reference = TokenizersBackend.from_pretrained(checkpoint, local_files_only=True)
    bridge.install()
    actual = AutoTokenizer.from_pretrained(
        "hygon/" + checkpoint.name, cache_dir=cache, local_files_only=True,
    )
    text = "hello world\n中文 café"
    expected_ids = reference.encode(text, add_special_tokens=False)
    assert actual.encode(text, add_special_tokens=False) == expected_ids
    assert actual.decode(expected_ids) == text


def test_ordinary_hub_subfolder_does_not_inherit_target_identity(checkpoint, hub_checkpoint):
    cache, snapshot = hub_checkpoint
    child = snapshot / "ordinary-llama"
    shutil.copytree(checkpoint, child)
    kwargs = {"cache_dir": cache, "local_files_only": True, "subfolder": child.name}
    name = "hygon/" + checkpoint.name
    reference = AutoTokenizer.from_pretrained(name, **kwargs)
    bridge.install()
    actual = AutoTokenizer.from_pretrained(name, **kwargs)
    text = "hello world\n中文 café"
    expected_ids = reference.encode(text, add_special_tokens=False)
    assert type(actual) is type(reference)
    assert actual.encode(text, add_special_tokens=False) == expected_ids
    assert actual.decode(expected_ids) == reference.decode(expected_ids)
    assert actual.padding_side == reference.padding_side


def test_local_checkpoint_with_reused_config_preserves_bytelevel_routing(checkpoint):
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    copied = checkpoint.parent / "local-copy" / checkpoint.name
    shutil.copytree(checkpoint, copied)
    reference = TokenizersBackend.from_pretrained(checkpoint, local_files_only=True)
    bridge.install()
    actual = AutoTokenizer.from_pretrained(copied, config=config, local_files_only=True)
    text = "hello world\n中文 café"
    expected_ids = reference.encode(text, add_special_tokens=False)
    assert actual.encode(text, add_special_tokens=False) == expected_ids
    assert actual.decode(expected_ids) == text


@pytest.mark.parametrize("source", ["local", "relative", "hub", "snapshot"])
@pytest.mark.parametrize("config_kind", ["empty", "unrelated"])
def test_target_tokenizer_uses_its_own_identity_with_explicit_config(
    checkpoint, hub_checkpoint, monkeypatch, source, config_kind,
):
    cache, snapshot = hub_checkpoint
    unrelated = checkpoint.parent / "ordinary-llama"
    shutil.copytree(checkpoint, unrelated)
    config = (LlamaConfig() if config_kind == "empty"
              else AutoConfig.from_pretrained(unrelated, local_files_only=True))
    original_identity = config._name_or_path
    monkeypatch.chdir(checkpoint.parent)
    name = {
        "local": checkpoint, "relative": "./" + checkpoint.name + "/.",
        "hub": "hygon/" + checkpoint.name, "snapshot": snapshot,
    }[source]
    reference = TokenizersBackend.from_pretrained(checkpoint, local_files_only=True)
    bridge.install()
    actual = AutoTokenizer.from_pretrained(
        name, config=config, cache_dir=cache, local_files_only=True,
    )
    text = "hello world\n中文 café"
    expected_ids = reference.encode(text, add_special_tokens=False)
    assert type(actual) is type(reference)
    assert actual.encode(text, add_special_tokens=False) == expected_ids
    assert actual.decode(expected_ids) == text
    assert config._name_or_path == original_identity


@pytest.mark.parametrize("hub_checkpoint", ["unrelated-org"], indirect=True)
@pytest.mark.parametrize("source", ["local", "hub", "snapshot"])
@pytest.mark.parametrize("config_kind", ["local", "hub"])
def test_non_target_tokenizer_is_not_routed_by_target_config(
    checkpoint, hub_checkpoint, source, config_kind,
):
    cache, snapshot = hub_checkpoint
    unrelated = checkpoint.parent / "ordinary-llama"
    shutil.copytree(checkpoint, unrelated)
    config = (AutoConfig.from_pretrained(checkpoint, local_files_only=True)
              if config_kind == "local"
              else LlamaConfig(_name_or_path="hygon/" + checkpoint.name))
    original_identity = config._name_or_path
    name = {
        "local": unrelated, "hub": "unrelated-org/" + checkpoint.name,
        "snapshot": snapshot,
    }[source]
    reference = AutoTokenizer.from_pretrained(
        name, config=config, cache_dir=cache, local_files_only=True,
    )
    bridge.install()
    actual = AutoTokenizer.from_pretrained(
        name, config=config, cache_dir=cache, local_files_only=True,
    )
    text = "hello world\n中文 café"
    expected_ids = reference.encode(text, add_special_tokens=False)
    assert type(actual) is type(reference)
    assert actual.encode(text, add_special_tokens=False) == expected_ids
    assert actual.decode(expected_ids) == reference.decode(expected_ids)
    assert actual.backend_tokenizer.to_str() == reference.backend_tokenizer.to_str()
    assert config._name_or_path == original_identity


@pytest.mark.parametrize("hub_checkpoint", ["unrelated-org", "hygon-fork"], indirect=True)
@pytest.mark.parametrize("local_collision", [False, True])
def test_other_hub_ids_keep_upstream_tokenizer_routing(
    checkpoint, hub_checkpoint, monkeypatch, local_collision,
):
    cache, snapshot = hub_checkpoint
    namespace = snapshot.parents[1].name.split("--")[1]
    model_name = namespace + "/" + checkpoint.name
    monkeypatch.chdir(checkpoint.parent)
    if local_collision:
        local = checkpoint.parent / namespace / checkpoint.name.lower()
        shutil.copytree(checkpoint, local)
    reference = AutoTokenizer.from_pretrained(
        model_name, cache_dir=cache, local_files_only=True,
    )
    text = "hello world\n中文 café"
    expected_ids = reference.encode(text, add_special_tokens=False)
    expected_decode = reference.decode(expected_ids)
    bridge.install()
    actual = AutoTokenizer.from_pretrained(
        model_name, cache_dir=cache, local_files_only=True,
    )
    assert type(actual) is type(reference)
    assert actual.encode(text, add_special_tokens=False) == expected_ids
    assert actual.decode(expected_ids) == expected_decode
    assert actual.backend_tokenizer.to_str() == reference.backend_tokenizer.to_str()


def test_bare_hub_id_is_not_treated_as_a_local_directory(checkpoint, hub_checkpoint, monkeypatch):
    cache, snapshot = hub_checkpoint
    shutil.copytree(snapshot.parents[1], cache / ("models--" + checkpoint.name))
    monkeypatch.chdir(cache)
    reference = AutoTokenizer.from_pretrained(
        checkpoint.name, cache_dir=cache, local_files_only=True,
    )
    bridge.install()
    actual = AutoTokenizer.from_pretrained(
        checkpoint.name, cache_dir=cache, local_files_only=True,
    )
    assert type(actual) is type(reference)
    assert actual.encode("hello world\n中文 café") == reference.encode("hello world\n中文 café")


def test_missing_relative_directory_is_not_a_local_alias(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    name = "unrelated-org/" + bridge._ALIASES[0]
    assert not bridge._MATCHER.fnmatch(name, bridge._ALIASES[2])


@pytest.mark.parametrize("selected_parent", ["local-models", "LOCAL-MODELS"])
def test_case_distinct_relative_directories_preserve_local_routing(
    checkpoint, monkeypatch, selected_parent,
):
    for parent_name in ("local-models", "LOCAL-MODELS"):
        shutil.copytree(checkpoint, checkpoint.parent / parent_name / checkpoint.name)
    monkeypatch.chdir(checkpoint.parent)
    reference = TokenizersBackend.from_pretrained(checkpoint, local_files_only=True)
    bridge.install()
    actual = AutoTokenizer.from_pretrained(
        selected_parent + "/" + checkpoint.name, local_files_only=True,
    )
    text = "hello world\n中文 café"
    expected_ids = reference.encode(text, add_special_tokens=False)
    assert actual.encode(text, add_special_tokens=False) == expected_ids
    assert actual.decode(expected_ids) == text


@pytest.mark.parametrize("hub_checkpoint", ["unrelated-org"], indirect=True)
def test_unreadable_local_probe_preserves_hub_routing(checkpoint, hub_checkpoint, monkeypatch):
    def refuse(name):
        raise PermissionError("directory listing denied")

    cache, _ = hub_checkpoint
    name = "unrelated-org/" + checkpoint.name
    reference = AutoTokenizer.from_pretrained(name, cache_dir=cache, local_files_only=True)
    bridge.install()
    monkeypatch.setattr(bridge, "Path", refuse)
    actual = AutoTokenizer.from_pretrained(name, cache_dir=cache, local_files_only=True)
    assert type(actual) is type(reference)
    assert actual.encode("hello world\n中文 café") == reference.encode("hello world\n中文 café")


@pytest.mark.parametrize("hub_checkpoint", ["unrelated-org"], indirect=True)
def test_local_provenance_is_isolated_between_threads(checkpoint, hub_checkpoint, monkeypatch):
    cache, _ = hub_checkpoint
    remote_name = "unrelated-org/" + checkpoint.name
    local_name = remote_name.lower()
    shutil.copytree(checkpoint, checkpoint.parent / local_name)
    monkeypatch.chdir(checkpoint.parent)
    bridge.install()
    barrier = threading.Barrier(2)

    def lookup(name):
        tokenization_auto.get_tokenizer_config(name, cache_dir=cache, local_files_only=True)
        barrier.wait(timeout=10)
        return bridge._MATCHER.fnmatch("unrelated-config", bridge._ALIASES[2])

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lookup, (local_name, remote_name)))
    assert results == [True, False]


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


@pytest.mark.parametrize("source", ["hub", "local"])
def test_real_core_hub_resolution_with_cached_tokenizer(
    checkpoint, hub_checkpoint, monkeypatch, source,
):
    from vllm.tokenizers.registry import get_tokenizer

    cache, _ = hub_checkpoint
    name = "hygon/" + checkpoint.name if source == "hub" else str(checkpoint)
    monkeypatch.setenv("VLLM_USE_MODELSCOPE", "False")
    bridge.install()
    actual = get_tokenizer(name, tokenizer_mode="hf", download_dir=str(cache))
    reference = TokenizersBackend.from_pretrained(checkpoint, local_files_only=True)
    text = "hello world\n中文 café"
    expected_ids = reference.encode(text, add_special_tokens=False)
    assert actual.encode(text, add_special_tokens=False) == expected_ids
    assert actual.decode(expected_ids) == text


def test_install_preserves_loader_identity_and_existing_patterns():
    loader = AutoTokenizer.from_pretrained.__func__
    config_reader = tokenization_auto.get_tokenizer_config
    original = tuple(tokenization_auto.MODEL_IDS_TO_TOKENIZERS_BACKEND)
    assert bridge.install()
    assert not bridge.install()
    assert AutoTokenizer.from_pretrained.__func__ is loader
    assert bridge._config_loader[0] is config_reader
    assert tokenization_auto.get_tokenizer_config is bridge._config_loader[1]
    assert tokenization_auto.get_tokenizer_config.__wrapped__ is config_reader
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


@pytest.mark.parametrize("source", ["hub", "snapshot"])
def test_original_case_hygon_identity_matches_without_config_context(checkpoint, source):
    name = ("hygon/" + checkpoint.name if source == "hub" else
            "/cache/models--hygon--" + checkpoint.name + "/snapshots/" + "a" * 40)
    assert bridge._MATCHER.fnmatch(name, bridge._ALIASES[1])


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


def test_foreign_config_reader_is_rejected_before_alias_publication(monkeypatch):
    original = tuple(tokenization_auto.MODEL_IDS_TO_TOKENIZERS_BACKEND)
    monkeypatch.setattr(tokenization_auto, "get_tokenizer_config", lambda *args, **kwargs: {})
    with pytest.raises(RuntimeError, match="config reader changed owner"):
        bridge.install()
    assert tuple(tokenization_auto.MODEL_IDS_TO_TOKENIZERS_BACKEND) == original


def test_unrelated_metaspace_tokenizer_keeps_original_class(checkpoint):
    root = checkpoint.rename(checkpoint.with_name("llama-sentencepiece"))
    before = AutoTokenizer.from_pretrained(root, local_files_only=True)
    bridge.install()
    after = AutoTokenizer.from_pretrained(root, local_files_only=True)
    assert type(after) is type(before)
    assert after.backend_tokenizer.to_str() == before.backend_tokenizer.to_str()


@pytest.mark.parametrize("explicit_config", [False, True])
def test_remote_tokenizer_still_wins(checkpoint, explicit_config):
    (checkpoint / "custom_tokenizer.py").write_text(
        "from transformers import TokenizersBackend\n"
        "class CustomTokenizer(TokenizersBackend):\n    pass\n"
    )
    config_path = checkpoint / "tokenizer_config.json"
    config = json.loads(config_path.read_text())
    config["auto_map"] = {"AutoTokenizer": [None, "custom_tokenizer.CustomTokenizer"]}
    config_path.write_text(json.dumps(config))
    bridge.install()
    kwargs = {"config": LlamaConfig()} if explicit_config else {}
    actual = AutoTokenizer.from_pretrained(
        checkpoint, trust_remote_code=True, local_files_only=True, **kwargs,
    )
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
