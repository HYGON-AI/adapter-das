# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from hcu_adapter.bridges.vllm_glm53_startup import (
    HIPC_EXPERTS,
    REFERENCE_EXPERTS,
    SPARSE_ATTENTION,
    infer_capabilities,
)


@pytest.fixture
def checkpoint(tmp_path):
    config = {
        "model_type": "glm5_next",
        "architectures": ["Glm5NextForConditionalGeneration"],
        "quantization_config": {
            "quant_method": "slimquant_w4a8", "weight_bits": 4, "group_size": -1,
            "sym": True, "w4_dir": True, "moe_int8_layers": [45],
        },
        "text_config": {
            "model_type": "glm5_next_text", "qk_rope_head_dim": 0,
            "kv_lora_rank": 512, "swiglu_limit": 10.0,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    return str(tmp_path)


def test_cli_defaults_add_only_missing_glm53_owners(checkpoint):
    argv = ["vllm", "serve", checkpoint, "--load_format=ipc_cache",
            "--enable-expert-parallel", "--dtype", "bfloat16"]
    assert infer_capabilities("gfx938", "0.33.0", frozenset(), argv) == {
        HIPC_EXPERTS, SPARSE_ATTENTION,
    }
    assert infer_capabilities("gfx938", "0.33.0", {REFERENCE_EXPERTS}, argv) == {
        SPARSE_ATTENTION,
    }
    assert infer_capabilities("gfx938", "0.33.0", {SPARSE_ATTENTION}, argv) == {
        HIPC_EXPERTS,
    }


@pytest.mark.parametrize("arch,version,command,opts", [
    ("gfx936", "0.33.0", "serve", []),
    ("gfx938", "0.32.0", "serve", []),
    ("gfx938", "0.33.0", "preload", []),
    ("gfx938", "0.33.0", "serve", ["--load-format", "auto"]),
    ("gfx938", "0.33.0", "serve", ["--help"]),
    ("gfx938", "0.33.0", "serve", ["--no-enable-expert-parallel"]),
    ("gfx938", "0.33.0", "serve", ["--dtype", "half"]),
    ("gfx938", "0.33.0", "serve", ["--hf-overrides.quantization_config.weight_bits", "8"]),
])
def test_defaults_are_scoped_to_the_audited_serve_route(checkpoint, arch, version, command, opts):
    argv = ["vllm", command, checkpoint, "--load-format", "ipc_cache",
            "--enable-expert-parallel", *opts]
    assert not infer_capabilities(arch, version, frozenset(), argv)


def test_yaml_options_and_positional_model_follow_vllm_precedence(checkpoint, tmp_path):
    serve = tmp_path / "serve.yaml"
    serve.write_text("model: {}\nload-format: ipc_cache\nenable-expert-parallel: true\n".format(checkpoint))
    argv = ["vllm", "serve", "--config", str(serve)]
    assert infer_capabilities("gfx938", "0.33.0", frozenset(), argv) == {
        HIPC_EXPERTS, SPARSE_ATTENTION,
    }

    other = tmp_path / "other"
    other.mkdir()
    (other / "config.json").write_text('{"model_type": "llama"}')
    positional = ["vllm", "serve", str(other), "--config", str(serve)]
    assert not infer_capabilities("gfx938", "0.33.0", frozenset(), positional)
    assert not infer_capabilities("gfx938", "0.33.0", frozenset(), [*argv, "--load-format=auto"])
