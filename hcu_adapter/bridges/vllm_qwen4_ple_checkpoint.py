# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Restore Core's PLE checkpoint export on the audited ROCm model.

Scheduling, checkpoint storage and state-copy kernels remain Core-owned.
Explicit HCU_CONFIG selection is required until model validation is complete.
"""

from __future__ import annotations

import ast
from dataclasses import replace
from functools import wraps
import hashlib
from importlib import import_module
import inspect
import json
import os
from pathlib import Path
from threading import RLock
import textwrap

from hcu_adapter.infra import hcu_config, registry
from hcu_adapter.infra.kill_switch import op_disabled

OP = "vllm_qwen4_ple_checkpoint"
TARGET = "vllm.models.qwen4_exp.amd.ple_layer.Qwen4ExpPLELayer"
FACTOR = "VLLM_HCU_ADAPTER_QWEN4_PLE_CHECKPOINT"
_HASHES = {
    "__init__": "9ccd050ff2cd48c3308c60bbd1559056cd8afb6becfd259a8e925ed38a2aa3bb",
    "get_state_shape": "1f80e311d8422f8efc31d50dbf0d66f5438ff14642a781a285b48442e6c7f68b",
    "_short_conv_dilated_dispatch": "5ae0d287f0355dff113a7ce066bcfe13eb2f839820ccc0957339a1e994c00c1a",
}
_lock = RLock()
_publication = None
_publishing = False
_failure = None


def _after_fork():
    global _lock, _failure
    _lock = RLock()
    if _publishing:
        _failure = "fork inherited incomplete Qwen4 PLE publication"


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def selected_mode():
    if op_disabled(OP):
        return "stock"
    return hcu_config.load()["ops"].get(OP, "stock")


def _check_bindings():
    global _failure
    if _failure:
        raise RuntimeError(_failure + "; restart the process")
    if _publication is None:
        return
    p = _publication
    if selected_mode() != "core":
        _failure = "Qwen4 PLE checkpoint policy changed"
        raise RuntimeError(_failure + "; restart the process")
    if any(vars(p["class"]).get(name) is not fn for name, fn in p["bindings"].items()):
        _failure = "Qwen4 PLE checkpoint owner changed"
        raise RuntimeError(_failure + "; restart the process")
    if p["factors"].get(FACTOR) is not _compile_factor:
        _failure = "Qwen4 PLE checkpoint compile-factor owner changed"
        raise RuntimeError(_failure + "; restart the process")


def require_healthy():
    """Read-only host-boundary check; never repair or publish bindings."""
    with _lock:
        if _publishing:
            raise RuntimeError("Qwen4 PLE checkpoint publication is incomplete")
        _check_bindings()
        if _publication is not None and _publication["pid"] != os.getpid():
            raise RuntimeError("activate Qwen4 PLE checkpoints in this fork first")


def _compile_factor():
    with _lock:
        try:
            _check_bindings()
            if _publication is None or _publication["pid"] != os.getpid():
                raise RuntimeError(
                    "Qwen4 PLE checkpoint factor needs process activation"
                )
        except BaseException as error:
            # Core skips failed factor getters; hash an invalid state instead.
            return json.dumps({"invalid": type(error).__name__})
        return _publication["factor"]


def _ast_hash(fn):
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    return hashlib.sha256(
        ast.dump(tree.body[0], include_attributes=False).encode()
    ).hexdigest()


def install():
    """Publish only the explicitly selected, source-audited missing contract."""
    global _publication, _publishing, _failure
    with _lock:
        _check_bindings()
        if _publication is not None:
            _publication["pid"] = os.getpid()
            return False
        mode = selected_mode()
        if mode == "stock":
            return False
        if mode != "core":
            raise ValueError(OP + " must select stock or core")
        from .vllm import detect_hcu, _installed_vllm_version
        from packaging.version import Version

        version = Version(_installed_vllm_version() or "0")
        if version.epoch or version.release[:2] != (0, 33) or not detect_hcu().detected:
            raise RuntimeError(
                "Qwen4 PLE checkpoint compatibility requires v0.33 on HCU"
            )
        cls = import_module("vllm.models.qwen4_exp.amd.ple_layer").Qwen4ExpPLELayer
        base = import_module("vllm.model_executor.layers.mamba.abstract")
        checkpoint = import_module("vllm.model_executor.layers.mamba.checkpoint")
        specs = import_module("vllm.v1.kv_cache_interface")
        envs = import_module("vllm.envs")
        # A newer Core must keep its own implementation, not be wrapped again.
        native = [
            vars(cls).get(name)
            for name in ("get_prefill_checkpoint_alignment", "get_kv_cache_spec")
        ]
        if any(fn is not None for fn in native):
            if all(
                inspect.isfunction(fn) and fn.__module__ == cls.__module__
                for fn in native
            ):
                return False
            raise RuntimeError("partial or foreign Qwen4 PLE checkpoint contract")
        for name, expected in _HASHES.items():
            fn = vars(cls).get(name)
            if not inspect.isfunction(fn) or _ast_hash(fn) != expected:
                raise RuntimeError("Qwen4 PLE checkpoint source drift: " + name)
        factors = envs.environment_variables
        if envs._is_envs_cache_enabled() or FACTOR in factors:
            raise RuntimeError(
                "install Qwen4 PLE checkpoints before env caching; factor must be unowned"
            )
        if registry.get(OP) is not None:
            raise RuntimeError(
                "Qwen4 PLE checkpoint runtime registration already owned"
            )
        original_init = cls.__init__
        original_dispatch = cls._short_conv_dilated_dispatch

        @wraps(original_init)
        def construct(self, *args, **kwargs):
            require_healthy()
            original_init(self, *args, **kwargs)
            self._checkpoint_exporter = checkpoint.MambaPrefillCheckpointExporter(
                state_len=self.conv_state_len
            )

        def alignment(self):
            return 1 if self.cache_config.mamba_cache_mode == "align" else None

        def kv_spec(self, vllm_config):
            spec = base.MambaBase.get_kv_cache_spec(self, vllm_config)
            if (
                self.get_prefill_checkpoint_alignment() is None
                or base.get_mamba_prefill_checkpoint_alignment(vllm_config) is None
                or not isinstance(spec, specs.MambaSpec)
            ):
                return spec
            grid = base.get_mamba_prefill_checkpoint_grid(vllm_config)
            if grid < self.conv_state_len:
                raise ValueError(
                    "PLE checkpoint grid is shorter than its convolution history"
                )
            return replace(
                spec, num_prefill_checkpoint_blocks=1, prefill_checkpoint_alignment=grid
            )

        @wraps(original_dispatch)
        def dispatch(
            self, inputs, residual, outer_residual, metadata, conv_state, conv_weights
        ):
            result = original_dispatch(
                self,
                inputs,
                residual,
                outer_residual,
                metadata,
                conv_state,
                conv_weights,
            )
            if metadata.num_prefills and metadata.checkpoint is not None:
                if metadata.non_spec_query_start_loc is None:
                    raise ValueError(
                        "PLE checkpoint requires non-speculative sequence offsets"
                    )
                mixed = metadata.spec_sequence_masks is not None
                token_indices = metadata.non_spec_token_indx if mixed else None
                if mixed and token_indices is None:
                    raise ValueError(
                        "mixed PLE checkpoint requires non-speculative token indices"
                    )
                self._checkpoint_exporter.export(
                    metadata.checkpoint,
                    raw_qkv=inputs[: metadata.num_actual_tokens],
                    conv_state=conv_state,
                    cu_seqlens=metadata.non_spec_query_start_loc,
                    token_indices=token_indices,
                )
            return result

        bindings = {
            "__init__": construct,
            "get_prefill_checkpoint_alignment": alignment,
            "get_kv_cache_spec": kv_spec,
            "_short_conv_dilated_dispatch": dispatch,
        }
        factor = json.dumps(
            {
                "mode": mode,
                "core": _HASHES,
                "adapter": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            },
            sort_keys=True,
        )
        # Register before touching Core; a failed clean registration cannot leave a wrapper.
        with registry.registration_transaction():
            registry.register(
                OP,
                "core",
                TARGET,
                registry.MECH_REBIND,
                source=__name__,
                detail="Delegate PLE history export to Core MambaPrefillCheckpointExporter",
            )
        _publishing = True
        try:
            factors[FACTOR] = _compile_factor
            for name, fn in bindings.items():
                setattr(cls, name, fn)
            _publication = {
                "class": cls,
                "bindings": bindings,
                "factors": factors,
                "factor": factor,
                "pid": os.getpid(),
            }
        except BaseException:
            _failure = "Qwen4 PLE checkpoint publication failed"
            raise
        finally:
            _publishing = False
        require_healthy()
        return True
