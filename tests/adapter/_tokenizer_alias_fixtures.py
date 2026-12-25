"""Shared offline ByteLevel checkpoint and isolated alias state."""

from contextvars import ContextVar
import json
import os
import shutil
import sys

import pytest

from hcu_adapter.infra import hcu_env

if (os.environ.get("_HCU_ADAPTER_ACTIVE_HOST") == "sglang"
        or hcu_env.resolve("HCU_ADAPTER_HOST")[0] == "sglang" or "sglang" in sys.modules):
    pytest.skip("Tokenizer aliases run in the pinned CPU and vLLM lanes", allow_module_level=True)


@pytest.fixture(autouse=True)
def isolated_patterns(monkeypatch):
    import fnmatch
    from transformers.models.auto import tokenization_auto
    from hcu_adapter.bridges import vllm_tokenizer_aliases as bridge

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
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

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
