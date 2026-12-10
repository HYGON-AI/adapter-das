"""Preserve upstream tokenizer routing for the audited Hygon checkpoint mirror."""

from importlib import import_module, metadata
import fnmatch
import posixpath
import re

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


class _CheckpointMatcher:
    def fnmatch(self, name, pattern):
        if pattern in _ALIASES and isinstance(name, str):
            name = posixpath.normpath(name)
            parts = name.split("/")
            if (
                len(parts) >= 3
                and parts[-3] == "models--hygon--" + _ALIASES[0]
                and parts[-2] == "snapshots"
                and re.fullmatch(r"[0-9a-f]{40}", parts[-1])
            ):
                name = _ALIASES[1]
        return fnmatch.fnmatch(name, pattern)

    def __getattr__(self, name):
        return getattr(fnmatch, name)


_MATCHER = _CheckpointMatcher()


def install() -> bool:
    """Retain the upstream loader and normalize only the audited mirror identities."""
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
    if auto.fnmatch is not fnmatch and auto.fnmatch is not _MATCHER:
        raise RuntimeError("Transformers tokenizer checkpoint matcher changed owner")
    missing = [alias for alias in _ALIASES if alias not in patterns]
    registry.register(
        op=_OP,
        impl="upstream-checkpoint-aliases",
        target="transformers.models.auto.tokenization_auto.MODEL_IDS_TO_TOKENIZERS_BACKEND",
        mechanism=registry.MECH_SEAM,
        source=__name__,
        detail="Hygon 70B W8A8 mirror, normalized local paths and exact Hub cache identity; upstream loader unchanged",
    )
    patterns.extend(missing)
    auto.fnmatch = _MATCHER
    return bool(missing)
