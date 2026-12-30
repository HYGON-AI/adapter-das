# SPDX-License-Identifier: Apache-2.0
"""DecodeBench per-consumer profile. Never infer a prefix from a padded graph width."""
LENGTHS = (4096, 65536, 131072, 147456)
LIMITS = tuple(n + 1024 for n in LENGTHS)


def history_stride(limit):
    if limit not in LIMITS:
        raise ValueError(f"Unsupported DecodeBench limit {limit}")
    return limit - 1024


def draft_pitch(upper):
    return next((n + 1024 for n in LENGTHS if n <= upper <= n + 1024), 0)


def tuned_bench(cfg):
    """The packed target layout is only valid for explicit HiSparse MTP3 runs."""
    from .ifb_config import fake_decode, fast_hisparse
    return (fake_decode(cfg) and fast_hisparse(cfg)
            and bool(cfg.additional_config.get("glm54_hs_radix"))
            and bool(cfg.additional_config.get("glm54_hs_wide"))
            and getattr(cfg.speculative_config, "num_speculative_tokens", None) == 3
            and cfg.scheduler_config.max_num_seqs in (8, 12, 16)
            and cfg.model_config.max_model_len in LIMITS)


def enabled(name, default):
    """Keep explicit experiment overrides local to the corresponding runner."""
    import os
    return os.getenv(name, "1" if default else "0") == "1"
