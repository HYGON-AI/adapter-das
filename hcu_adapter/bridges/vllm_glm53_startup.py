# SPDX-License-Identifier: Apache-2.0
"""Select the defaults for the GLM-5.3 SlimQuant IPC serve command."""

from argparse import ArgumentError, ArgumentParser, BooleanOptionalAction
from pathlib import Path
import sys

from packaging.version import Version

HIPC_EXPERTS = "glm53-hipc-experts"
SPARSE_ATTENTION = "glm53-gfx938-sparse-attention"
REFERENCE_EXPERTS = "glm53-int8-reference"
SLIMQUANT_PRELOAD = "glm53-slimquant-preload"


def _serve_options(argv):
    if list(argv[1:2]) != ["serve"]:
        return None
    entry = Path(argv[0])
    if entry.name != "vllm" and tuple(entry.parts[-4:]) != ("vllm", "entrypoints", "cli", "main.py"):
        return None
    tokens = argv[2:]
    if any(arg in ("--", "-h") or arg.split("=", 1)[0] == "--help" for arg in tokens):
        return None
    model = tokens[0] if tokens and not tokens[0].startswith("-") else None
    parser = ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("--config")
    parser.add_argument("--model")
    parser.add_argument("--revision")
    parser.add_argument("--load-format", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--kv-cache-dtype", default="auto")
    parser.add_argument("--quantization")
    parser.add_argument("--hf-config-path")
    parser.add_argument("--config-format", default="auto")
    parser.add_argument("--enable-expert-parallel", action=BooleanOptionalAction)

    def normalize(args):
        for arg in args:
            if arg.startswith("--"):
                key, sep, value = arg.partition("=")
                yield key.replace("_", "-") + sep + value
            else:
                yield arg

    try:
        options, _ = parser.parse_known_args(list(normalize(tokens)))
        model = options.model or model
        if options.config:
            from vllm.utils.argparse_utils import FlexibleArgumentParser

            if "--config" not in tokens:
                return None  # Match the native parser's YAML expansion.
            yaml_parser = FlexibleArgumentParser(add_help=False)
            yaml_parser.add_argument("--enable-expert-parallel", action=BooleanOptionalAction)
            tokens = yaml_parser.load_config_file(options.config) + tokens
            options, _ = parser.parse_known_args(list(normalize(tokens)))
    except (ArgumentError, OSError, ValueError):
        # The official parser owns diagnostics for invalid CLI syntax.
        return None
    if any(arg.split("=", 1)[0].replace("_", "-").split(".", 1)[0] == "--hf-overrides"
           for arg in tokens):
        return None
    options.model = model or options.model
    return options


def infer_capabilities(architecture, vllm_version, requested_capabilities, argv=None):
    """Resolve model defaults before activation, without changing environment policy."""
    if architecture != "gfx938" or SLIMQUANT_PRELOAD in requested_capabilities:
        return frozenset()
    version = Version(vllm_version)
    if version.epoch or version.release[:2] != (0, 33):
        return frozenset()
    options = _serve_options(sys.argv if argv is None else argv)
    if (
        options is None or not options.model or options.load_format != "ipc_cache"
        or not options.enable_expert_parallel or options.hf_config_path
        or options.config_format not in ("auto", "hf")
        or options.quantization not in (None, "slimquant_w4a8")
        or options.dtype not in ("auto", "bfloat16")
        or options.kv_cache_dtype not in ("auto", "bfloat16")
    ):
        return frozenset()

    from vllm.transformers_utils.repo_utils import get_hf_file_to_dict
    from vllm.transformers_utils.utils import maybe_model_redirect

    checkpoint = get_hf_file_to_dict(
        "config.json", maybe_model_redirect(options.model), revision=options.revision,
    )
    if not isinstance(checkpoint, dict) or checkpoint.get("model_type") != "glm5_next":
        return frozenset()
    if "Glm5NextForConditionalGeneration" not in (checkpoint.get("architectures") or ()):
        return frozenset()
    quant = checkpoint.get("quantization_config")
    text = checkpoint.get("text_config")
    if not isinstance(quant, dict) or not isinstance(text, dict):
        return frozenset()
    if (quant.get("quant_method") != "slimquant_w4a8" or quant.get("weight_bits") != 4
            or quant.get("group_size") != -1 or quant.get("sym") is not True
            or quant.get("w4_dir") is not True or quant.get("moe_int8_layers") != [45]
            or text.get("model_type") != "glm5_next_text"
            or text.get("qk_rope_head_dim") != 0 or text.get("kv_lora_rank") != 512
            or text.get("swiglu_limit") != 10.0):
        return frozenset()

    defaults = {SPARSE_ATTENTION}
    if REFERENCE_EXPERTS not in requested_capabilities:
        defaults.add(HIPC_EXPERTS)
    return frozenset(defaults - requested_capabilities)
