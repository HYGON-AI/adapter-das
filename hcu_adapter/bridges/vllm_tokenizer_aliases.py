"""Preserve upstream tokenizer routing for the audited Hygon checkpoint mirror."""

from importlib import import_module, metadata

from packaging.version import Version

from hcu_adapter.infra import registry
from hcu_adapter.infra.kill_switch import op_disabled

_OP = "vllm_tokenizer_aliases"
_UPSTREAM_PATTERN = "deepseek-ai/deepseek-r1-distill-llama-*"
_ALIASES = (
    "deepseek-r1-distill-llama-70b-quantized.w8a8",
    "hygon/deepseek-r1-distill-llama-70b-quantized.w8a8",
    "*/deepseek-r1-distill-llama-70b-quantized.w8a8",
)


def install() -> bool:
    """Extend the existing checkpoint allowlist without replacing any callable."""
    version = Version(metadata.version("transformers"))
    if not Version("5.16.1") <= version < Version("5.21.0"):
        return False
    if op_disabled(_OP):
        return False
    auto = import_module("transformers.models.auto.tokenization_auto")
    patterns = getattr(auto, "MODEL_IDS_TO_TOKENIZERS_BACKEND", None)
    if (
        type(patterns) is not list
        or any(type(pattern) is not str for pattern in patterns)
        or _UPSTREAM_PATTERN not in patterns
    ):
        raise RuntimeError("Transformers tokenizer checkpoint allowlist drift")
    missing = [alias for alias in _ALIASES if alias not in patterns]
    registry.register(
        op=_OP,
        impl="upstream-checkpoint-aliases",
        target="transformers.models.auto.tokenization_auto.MODEL_IDS_TO_TOKENIZERS_BACKEND",
        mechanism=registry.MECH_SEAM,
        source=__name__,
        detail="Hygon 70B W8A8 mirror and local basename only; upstream loader unchanged",
    )
    patterns.extend(missing)
    return bool(missing)
