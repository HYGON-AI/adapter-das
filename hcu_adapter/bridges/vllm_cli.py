# SPDX-License-Identifier: Apache-2.0
"""Route out-of-tree vLLM CLI switches through the native additional config."""

import argparse
from dataclasses import dataclass
from threading import RLock


@dataclass(frozen=True)
class _Switch:
    flag: str
    key: str
    help: str
    validate: object


_lock = RLock()
_switches: dict[str, _Switch] = {}


def register_config_switch(flag, key, *, help, validate):
    if not flag.startswith("--") or not key or not callable(validate):
        raise ValueError("Invalid HCU CLI switch")
    switch = _Switch(flag, key, help, validate)
    with _lock:
        for registered in _switches.values():
            if registered.flag == flag or registered.key == key:
                if registered == switch:
                    return
                raise RuntimeError("Conflicting HCU CLI switch: " + flag)
        _switches[flag] = switch


def add_config_switches(parser):
    """Called on the engine parser by the upstream platform hook."""
    if parser is None or getattr(parser, "_hcu_cli_switches_added", False):
        return
    with _lock:
        switches = tuple(_switches.values())
    if parser.get_default("additional_config") is None:
        return
    from .vllm_gemm import BACKENDS, KEY

    # 0.36 validates LinearBackend as a closed Literal. Transport the HCU
    # provider as a native compile factor in additional_config instead.
    native = next((a for a in parser._actions if "--linear-backend" in a.option_strings), None)
    if native is not None:
        if native.choices is not None and "boltops" not in native.choices:
            native.choices = [*native.choices, "boltops"]
        parser.add_argument("--gemm-backend", dest="_hcu_gemm", choices=BACKENDS,
                            default=argparse.SUPPRESS,
                            help="HCU dense linear GEMM provider. Default follows vLLM.")
    bindings = {}
    for switch in switches:
        dest = "_hcu_cli_" + switch.key
        parser.add_argument(switch.flag, dest=dest, action="store_true",
                            default=argparse.SUPPRESS, help=switch.help)
        bindings[dest] = switch

    # Core's EngineArgs only accepts dataclass fields. Fold just this parser's
    # flags into a real field after parsing, so JSON merging is order independent.
    parse = parser.parse_known_args

    def parse_known_args(args=None, namespace=None):
        parsed, remaining = parse(args, namespace)
        gemm = vars(parsed).pop("_hcu_gemm", None)
        if getattr(parsed, "linear_backend", None) == "boltops":
            if gemm == "auto":
                parser.error("--gemm-backend auto conflicts with --linear-backend boltops")
            gemm = "boltops"
            parsed.linear_backend = "auto"
        if gemm is not None:
            extra = dict(parsed.additional_config or {})
            if KEY in extra and extra[KEY] != gemm:
                parser.error(f"--gemm-backend conflicts with --additional-config {KEY}")
            if gemm == "boltops":
                if getattr(parsed, "linear_backend", "auto") != "auto":
                    parser.error("--gemm-backend boltops conflicts with --linear-backend")
                extra[KEY] = gemm
                parsed.additional_config = extra
        for dest, switch in bindings.items():
            if not vars(parsed).pop(dest, False):
                continue
            extra = dict(parsed.additional_config or {})
            enabled = {"enabled": True}
            if switch.key in extra:
                current = extra[switch.key]
                if (not isinstance(current, dict) or current.keys() != enabled.keys()
                        or current["enabled"] is not True):
                    parser.error(f"{switch.flag} conflicts with --additional-config {switch.key}")
            extra[switch.key] = enabled
            parsed.additional_config = extra
        return parsed, remaining

    parser.parse_known_args = parse_known_args
    parser._hcu_cli_switches_added = True


def validate_config_switches(config):
    with _lock:
        switches = tuple(_switches.values())
    for switch in switches:
        switch.validate(config)
