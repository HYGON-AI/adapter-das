# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""M3 W16A16 candidate using the 028 public aiter.moe API, raw Triton layout."""

import logging
import os
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from copy import copy
from functools import wraps
from threading import RLock
from weakref import WeakKeyDictionary, ref

import torch

from hcu_adapter.infra.kill_switch import op_disabled

OP = "vllm_minimax_m3_aiter"
_DISABLED = f"M3 AITER MoE disabled by HCU_DISABLE_OPS={OP}. Restart with --moe-backend triton."
_TENSORIZER_UNSUPPORTED = (
    "M3 AITER does not support Tensorizer loading or export in vLLM 0.33. "
    "Tensorizer restores live interleaved W13 without guaranteeing that the "
    "AITER MoE kernel is rebuilt. Use --load-format sharded_state or a regular "
    "checkpoint instead."
)
_OP = None
_SCOPE_PID = None
_SCOPE_M3 = False
_CHECKED_MAPS = {}
# A layer can outlive its original Core buffer when weights are reloaded.
_LAYER_MAPS = WeakKeyDictionary()


def _is_m3(config):
    hf = getattr(getattr(config, "model_config", None), "hf_config", None)
    return (
        getattr(hf, "model_type", None) == "minimax_m3_vl"
        and getattr(hf, "architectures", None) == ["MiniMaxM3SparseForConditionalGeneration"]
    )


def configure(config):
    global _SCOPE_PID, _SCOPE_M3
    _SCOPE_PID = os.getpid()
    _SCOPE_M3 = False
    if _is_m3(config):
        # Both the controller and spawn workers run this before loading weights.
        if config.kernel_config.moe_backend == "aiter":
            if op_disabled(OP):
                raise RuntimeError(_DISABLED)
            load_format = getattr(getattr(config, "load_config", None), "load_format", None)
            if load_format == "tensorizer":
                raise RuntimeError(_TENSORIZER_UNSUPPORTED)
        _SCOPE_M3 = True


def scoped():
    from vllm.config import get_current_vllm_config_or_none

    # Only forward execution outside a config context needs the worker fallback.
    current = get_current_vllm_config_or_none()
    if current is not None:
        return _is_m3(current)
    return _SCOPE_PID == os.getpid() and _SCOPE_M3


def matches(m):
    return str(getattr(m.activation, "value", m.activation)) == "swigluoai_uninterleave"


def support(m):
    if not scoped():
        return False, "M3 AITER candidate is model-scoped"
    if op_disabled(OP):
        return False, _DISABLED
    if (
        m.moe_backend != "aiter" or m.in_dtype != torch.bfloat16
        or m.swiglu_alpha != 1.702 or m.swiglu_beta != 1.0 or m.swiglu_limit != 7.0
        or m.activation_situ_beta is not None or m.activation_situ_linear_beta is not None
    ):
        return False, "M3 requires explicit AITER and BF16 OAI alpha=1.702 beta=1 limit=7"
    return True, None


def _publish_map(mapping, key, version, layer, table, snapshot):
    if snapshot is not None:
        # Captured Graphs must keep their original device addresses.
        with torch.inference_mode():
            snapshot.copy_(table)
        table = snapshot
    if layer is not None:
        _LAYER_MAPS[layer] = table
    owner = ref(mapping, lambda _: _CHECKED_MAPS.pop(key, None))
    _CHECKED_MAPS[key] = (owner, version, table)
    return table


def _check_placement(entries, rank, size, strategy):
    """Check both ownership and slot order against Core's effective placement."""
    if not 0 <= rank < size:
        raise ValueError("M3 AITER EP rank is outside its expert group")
    if strategy == "linear":
        count, extra = divmod(len(entries), size)
        start = rank * count + min(rank, extra)
        owned = range(start, start + count + (rank < extra))
    elif strategy == "round_robin":
        owned = range(rank, len(entries), size)
    else:
        raise ValueError(f"Unsupported M3 AITER expert placement: {strategy}")
    actual = [(expert, slot) for expert, slot in enumerate(entries) if slot != -1]
    if actual != [(expert, slot) for slot, expert in enumerate(owned)]:
        raise ValueError(f"M3 AITER expert map disagrees with {strategy} placement on EP rank {rank}")


def _canonical_map(mapping, global_experts, local_experts, *, layer=None, pending=None,
                   placement=None):
    """Check the static EP assignment before capture, not once per token."""
    if mapping is None:
        raise ValueError("M3 AITER EP requires an explicit expert map")
    if (
        mapping.ndim != 1 or mapping.dtype not in (torch.int32, torch.int64)
        or mapping.numel() not in (global_experts, global_experts + 1)
    ):
        raise ValueError("M3 AITER requires an integer expert map of size E or E+1")

    # Inference tensors have no version counter. Never let an in-place write to
    # Core's buffer change the table read by eager execution or a captured Graph.
    if mapping.is_cuda:
        version = None if mapping.is_inference() else mapping._version
        key = (os.getpid(), id(mapping), global_experts, local_experts)
        cached = _CHECKED_MAPS.get(key)
        if cached is not None and cached[0]() is not mapping:
            cached = None
        if layer is None:
            # Forward has no placement information. Only the load/update path
            # may publish a new snapshot, even if all local slots are present.
            if cached is None or cached[1] != version:
                raise RuntimeError(
                    "M3 AITER expert map must be validated before Graph capture or eager execution"
                )
            return cached[2]
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("M3 AITER expert map must be validated before Graph capture")
        table = mapping[:global_experts].detach().clone()
    else:
        table = mapping[:global_experts]

    # Ignore the optional padding sentinel. A 0/1 ownership mask can have
    # either length too, but cannot cover every local slot exactly once in EP.
    entries = table.tolist()
    slots = sorted(slot for slot in entries if slot != -1)
    if slots != list(range(local_experts)):
        raise ValueError(
            "M3 AITER requires a canonical global-to-local expert map, not an expert mask: "
            "each local slot must occur once and nonlocal entries must be -1"
        )
    if placement is not None:
        _check_placement(entries, *placement)
    if mapping.is_cuda:
        snapshot = _LAYER_MAPS.get(layer)
        if snapshot is None and cached is not None:
            snapshot = cached[2]
        if snapshot is not None:
            if (snapshot.shape != table.shape or snapshot.dtype != table.dtype
                    or snapshot.device != table.device):
                raise RuntimeError("M3 AITER expert map layout changed; recapture the Graph")
        update = (mapping, key, version, layer, table, snapshot)
        if pending is None:
            return _publish_map(*update)
        pending.append(update)
    return table


def can_reload_m3(config):
    # Core can replace model_config, but not the backend or executor topology.
    # Avoid collectives across separate DP executors or unsupported PCP groups.
    parallel = getattr(config, "parallel_config", None)
    return (
        getattr(getattr(config, "kernel_config", None), "moe_backend", None) == "aiter"
        and (getattr(parallel, "enable_expert_parallel", False)
             or getattr(parallel, "tensor_parallel_size", 1) > 1)
        and getattr(parallel, "data_parallel_size", 1) == 1
        and getattr(parallel, "prefill_context_parallel_size", 1) == 1
    )


def uses_m3_aiter(config):
    return _is_m3(config) and config.kernel_config.moe_backend == "aiter"


def requires_ep_maps(config):
    return uses_m3_aiter(config) and config.parallel_config.enable_expert_parallel


def validate_resolved_worker(config):
    """Both TP and EP need the Worker that exports logical W13 shards."""
    if not uses_m3_aiter(config):
        return
    from hcu_adapter.bridges.vllm_model_load import model_mutation_guard_unavailable_reason

    # Use the shared load/update coverage check after Core and the extension
    # selector have both resolved the worker. EP also needs the map snapshot.
    reason = model_mutation_guard_unavailable_reason(config)
    if reason is not None:
        mode = "EP" if requires_ep_maps(config) else "TP"
        raise RuntimeError(
            f"M3 AITER {mode} requires the Adapter worker for safe W13 export "
            f"and updates: {reason}. "
            "Use --distributed-executor-backend mp with the default worker "
            "or select --moe-backend triton."
        )


def check_ep_config(config, *, expected, aiter=None):
    # Core's update_config can replace model_config without replacing the model.
    if (requires_ep_maps(config) != expected
            or (aiter is not None and uses_m3_aiter(config) != aiter)):
        raise RuntimeError(
            "M3 AITER configuration disagrees with the loaded model. "
            "Restore the original configuration. If the update already started, "
            "reload the full model on all workers."
        )


class UpdateStage:
    """Vote on an all-worker update RPC. Only commit if succeeded is true."""

    def __init__(self, config, *, enabled, operation="weight update"):
        self.operation = operation
        self.succeeded = False
        self.group = None
        if not enabled or config.parallel_config.world_size == 1:
            return
        from vllm.distributed.parallel_state import get_world_group

        # M3 AITER has DP=PCP=1. Never wait on a different executor's ranks.
        parallel = config.parallel_config
        group = get_world_group()
        if group.world_size != parallel.world_size or group.cpu_group is None:
            raise RuntimeError("M3 AITER EP update requires the executor's CPU group")
        self.group = group
        self.ordered_replies = (
            parallel.distributed_executor_backend == "mp" and not parallel.enable_fault_tolerance
        )

    def __enter__(self):
        return self

    def check_reload_policy(self, aiter, needs_maps):
        """Agree on participation in future votes before retiring any engine."""
        group = self.group
        if group is None:
            return
        with torch.inference_mode(False):
            count = torch.tensor([aiter, needs_maps], device="cpu", dtype=torch.int32)
            torch.distributed.all_reduce(
                count, op=torch.distributed.ReduceOp.SUM, group=group.cpu_group,
            )
        if any(total not in (0, group.world_size) for total in count.tolist()):
            raise RuntimeError("Workers disagree on M3 AITER or EP for full reload. "
                               "Restore consistent model configuration on all ranks.")

    def __exit__(self, exc_type, error, traceback):
        group = self.group
        if group is None:
            self.succeeded = exc_type is None
            return False
        rank = group.rank_in_group
        # The minimum identifies a failing worker without serializing errors.
        with torch.inference_mode(False):
            vote = torch.tensor([rank if exc_type else group.world_size],
                                device="cpu", dtype=torch.int32)
            torch.distributed.all_reduce(
                vote, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group,
            )
        failed_rank = vote.item()
        self.succeeded = failed_rank == group.world_size
        if self.succeeded:
            return False
        # v0.33 MP reads all-worker responses in rank order and stops at the
        # first error. Report failure on the final queue so no stale reply is
        # consumed by the next RPC. Every rank still rejects the same stage.
        if self.ordered_replies and rank != group.world_size - 1:
            if isinstance(error, Exception):
                logging.getLogger(__name__).exception("M3 %s failed on rank %d", self.operation, rank)
                return True
            return False
        if exc_type is None:
            raise RuntimeError(f"M3 AITER {self.operation} failed on another rank ({failed_rank})")
        return False


def _aiter_layers(model):
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        AiterUnquantizedExperts,
    )

    for layer in model.modules():
        if not isinstance(layer, RoutedExperts) or not matches(layer.moe_config):
            continue
        kernel = getattr(layer.quant_method, "moe_kernel", None)
        experts = getattr(kernel, "fused_experts", None)
        if isinstance(experts, AiterUnquantizedExperts):
            yield layer, experts


def validate_loaded_expert_maps(worker, *, expected=None):
    """Verify Core's effective policy and the map exposed by each EP layer."""
    # Only a full load may change ownership. A reload or transfer must still
    # match the existing model when it commits, even after a config override.
    aiter = None
    if expected is None:
        expected = worker._m3_ep_loaded
        aiter = getattr(worker, "_m3_aiter_loaded", None)
    check_ep_config(worker.vllm_config, expected=expected, aiter=aiter)
    if not expected:
        return

    # A later layer can reject an update. Do not change any cached table or
    # Graph-visible storage until every policy, layout and assignment passes.
    pending = []
    for layer, experts in _aiter_layers(worker.model_runner.get_model()):
        m = layer.moe_config
        if m.moe_parallel_config.ep_size <= 1:
            continue
        if getattr(experts, "consumes_expert_mask", None) is not False:
            raise RuntimeError(
                "M3 AITER EP requires Core to honor consumes_expert_mask=False "
                "on AiterUnquantizedExperts"
            )
        parallel = m.moe_parallel_config
        placement = (parallel.ep_rank, parallel.ep_size, layer.expert_placement_strategy)
        _canonical_map(layer.expert_map, m.num_experts, m.num_local_experts,
                       layer=layer, pending=pending, placement=placement)
    for update in pending:
        _publish_map(*update)


_VALIDATE_EXPERT_CONVERSION = ContextVar("m3_validate_expert_conversion", default=None)
_INITIAL_SHAPES = ContextVar("m3_initial_shapes", default=None)


def _projection_shape(m, name):
    # RoutedExperts receives a full projection before Core slices the TP
    # dimension. EP partitions experts instead and has effective TP size 1.
    intermediate = m.intermediate_size_per_partition * m.moe_parallel_config.tp_size
    return ((m.hidden_dim, intermediate) if name == "w2_weight"
            else (intermediate, m.hidden_dim))


def _check_expert_tensor(name, tensor, expected):
    if tensor.shape != expected or tensor.dtype != torch.bfloat16:
        raise RuntimeError(
            f"M3 AITER invalid expert shard {name}: expected {expected} BF16, "
            f"got {tuple(tensor.shape)} {tensor.dtype}"
        )


def _validate_expert_keys(layer, records):
    # Core can finalize a short layer (e.g. padding), and a duplicate shard
    # can satisfy its element count. M3 AITER admits only unpadded weights.
    m = layer.moe_config
    if m.moe_parallel_config.ep_size > 1:
        local = {i for i, slot in enumerate(layer.expert_map[:m.num_experts].tolist())
                 if slot >= 0}
    else:
        local = set(range(m.num_local_experts))
    name = getattr(layer, "layer_name", "M3 AITER")
    if len(local) != m.num_local_experts:
        raise RuntimeError(f"{name}: invalid local expert count during reload")
    required = {(expert, shard) for expert in local for shard in ("w1", "w2", "w3")}
    for param_name, expert, shard in records:
        if expert not in local:
            continue
        expected = "w2_weight" if shard == "w2" else "w13_weight"
        if param_name != expected or (expert, shard) not in required:
            raise RuntimeError(f"{name}: duplicate or invalid expert shard {expert}/{shard}")
        required.remove((expert, shard))
    if required:
        expert, shard = min(required)
        raise RuntimeError(f"{name}: missing expert shard {expert}/{shard}")
    return local


def _validate_expert_shards(layer, info):
    local = _validate_expert_keys(layer, (
        (name, args.arguments["expert_id"], args.arguments["shard_id"])
        for name, args in info.loaded_weights if name in ("w13_weight", "w2_weight")
    ))
    if info.load_numel != info.load_numel_total:
        raise RuntimeError(f"{getattr(layer, 'layer_name', 'M3 AITER')}: incomplete unpadded expert weights")
    # Keep reload checks at the conversion boundary so a receiving worker
    # can drain its remaining broadcasts before reporting a bad projection.
    for name, args in info.loaded_weights:
        if name in ("w13_weight", "w2_weight"):
            _check_expert_tensor(name, args.arguments["loaded_weight"],
                                 _projection_shape(layer.moe_config, name))

    # Core immediately restores these live parameters after packing. The
    # next checkpoint starts from separate meta tensors with the raw loader.
    # Capture only local IDs, never the layer or the checkpoint tensors.
    global_experts = layer.moe_config.num_experts

    def packed_loader(param, loaded_weight, weight_name, shard_id, expert_id,
                      return_success=False):
        if 0 <= expert_id < global_experts and expert_id not in local:
            return False if return_success else None
        raise RuntimeError(
            f"M3 AITER expert layer already packed: unexpected {weight_name} "
            f"shard {expert_id}/{shard_id}"
        )

    owners = info.kernel_tensors[0]
    for name in ("w13_weight", "w2_weight"):
        owners[name].weight_loader = packed_loader


def _initial_expert_loader(param, loaded_weight, weight_name, shard_id, expert_id,
                           return_success=False):
    # Keep the bound loader on the parameter so Core's meta snapshot can
    # detach its layer reference. Never capture the layer in a closure.
    shapes = _INITIAL_SHAPES.get()
    if shapes is not None:
        _check_expert_tensor(weight_name, loaded_weight, shapes[param])
    success = param._m3_loader(
        param=param, loaded_weight=loaded_weight, weight_name=weight_name,
        shard_id=shard_id, expert_id=expert_id, return_success=True,
    )
    if shapes is not None and success and not param.is_meta:
        # Core snapshots parameter attributes before loading. A list created
        # at registration could be shared by future reloads.
        if not hasattr(param, "_m3_keys"):
            param._m3_keys = []
        param._m3_keys.append((expert_id, shard_id))
    return success if return_success else None


_SHARDED_LOAD_LOCK = RLock()
_CHECK_SHARDED = ContextVar("m3_check_sharded", default=False)


@contextmanager
def _guard_sharded_load():
    """Check incoming tensors before Core narrows a destination for padding."""
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.model_loader.sharded_state_loader import ShardedStateLoader

    # Core creates the loader inside load_model. Limit the override to this
    # context and use a private loader copy so no iterator survives the load.
    with _SHARDED_LOAD_LOCK:
        original = ShardedStateLoader.load_weights

        @wraps(original)
        def checked(loader, model, model_config):
            if not _CHECK_SHARDED.get():
                return original(loader, model, model_config)
            # Core filters tied entries by storage and can keep a name
            # outside RoutedExperts. Cover all aliases of each expert.
            experts = {}
            for layer in model.modules():
                if not isinstance(layer, RoutedExperts) or not matches(layer.moe_config):
                    continue
                for name in ("w13_weight", "w2_weight"):
                    weight = getattr(layer, name)
                    experts[weight.device, weight.data_ptr()] = weight

            expected = {}
            for key, param in model.named_parameters(remove_duplicate=False):
                weight = experts.get((param.device, param.data_ptr()))
                if weight is not None:
                    if param.dtype != weight.dtype or not param.is_set_to(weight):
                        raise RuntimeError(f"Unexpected M3 AITER expert alias: {key}")
                    expected[key] = tuple(weight.shape)

            def checked_files(paths):
                for key, tensor in loader.iterate_over_files(paths):
                    if key in expected:
                        _check_expert_tensor(key, tensor, expected[key])
                    yield key, tensor

            guarded = copy(loader)
            guarded.iterate_over_files = checked_files
            return original(guarded, model, model_config)

        token = _CHECK_SHARDED.set(True)
        ShardedStateLoader.load_weights = checked
        try:
            yield
        finally:
            ShardedStateLoader.load_weights = original
            _CHECK_SHARDED.reset(token)


@contextmanager
def track_initial_experts(config, *, enabled):
    # Full tensor formats don't go through RoutedExperts.weight_loader.
    load_format = getattr(getattr(config, "load_config", None), "load_format", None)
    if not enabled or load_format in ("dummy", "tensorizer"):
        yield
        return
    if load_format in ("sharded_state", "runai_streamer_sharded"):
        with _guard_sharded_load():
            yield
        return
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    pending = {}
    shapes = {}

    def register(parent, name, layer):
        # MoERunner registers its RoutedExperts after create_weights. Scope
        # the process-wide registration hook to this worker's load context.
        if (_VALIDATE_EXPERT_CONVERSION.get() is not validate
                or not isinstance(layer, RoutedExperts) or layer in pending
                or not matches(layer.moe_config)):
            return
        pending[layer] = []
        for key in ("w13_weight", "w2_weight"):
            param = getattr(layer, key)
            shapes[param] = _projection_shape(layer.moe_config, key)
            param._m3_loader = param.weight_loader
            param.weight_loader = _initial_expert_loader
            pending[layer].append((key, param))

    def restore(params):
        for _, param in params:
            shapes.pop(param, None)
            param.weight_loader = param._m3_loader
            del param._m3_loader
            if hasattr(param, "_m3_keys"):
                del param._m3_keys

    def validate(w13):
        for layer, params in pending.items():
            if layer.w13_weight is w13 or layer.w13_weight.is_set_to(w13):
                _validate_expert_keys(layer, (
                    (key, expert, shard) for key, param in params
                    for expert, shard in getattr(param, "_m3_keys", ())
                ))
                restore(pending.pop(layer))
                return
        raise RuntimeError("Untracked M3 AITER expert conversion during initial load")

    hook = torch.nn.modules.module.register_module_module_registration_hook(register)
    token = _VALIDATE_EXPERT_CONVERSION.set(validate)
    shape_token = _INITIAL_SHAPES.set(shapes)
    try:
        yield
        if pending:
            raise RuntimeError("Incomplete M3 AITER expert conversion during initial load")
    finally:
        _INITIAL_SHAPES.reset(shape_token)
        _VALIDATE_EXPERT_CONVERSION.reset(token)
        hook.remove()
        for params in pending.values():
            restore(params)


class ExpertReload:
    """Validate the local checkpoint shards before Core discards its load records."""

    def __init__(self, model, *, transfer=False):
        # Checkpoint transfer engines restore the parameters on meta at start.
        # Engines writing preprocessed kernel weights do not use this protocol.
        self.pending = {
            layer for layer, _ in _aiter_layers(model)
            if hasattr(layer, "w2_weight") and (not transfer or layer.w13_weight.is_meta)
        }

        self.routes = {}
        self.loaded_routes = set()
        if self.pending:
            biases = set()
            for module in model.modules():
                gate = getattr(module, "gate", None)
                if gate is None or not hasattr(module, "e_score_correction_bias"):
                    continue
                prefix = getattr(gate, "prefix", None) or "gate"
                self.routes[gate, "weight"] = f"{prefix}.weight"
                # Core skips this shared parameter during layerwise reload.
                bias = module.e_score_correction_bias
                if bias is not None and bias not in biases:
                    biases.add(bias)
                    name = "e_score_correction_bias"
                    self.routes[module, name] = f"{prefix}: {name}"

    def guard_routes(self, stack):
        # Bind after Core installs meta parameters. Keep coverage across RPCs,
        # but restore all loaders when leaving this RPC, including on failure.
        def bind(key):
            module, attr = key
            owner = getattr(module, attr)
            name = self.routes[key]
            loader = owner.weight_loader

            @wraps(loader)
            def checked(param, loaded_weight):
                if key in self.loaded_routes:
                    raise RuntimeError(f"M3 AITER duplicate routing parameter: {name}")
                if loaded_weight.shape != param.shape:
                    raise ValueError(f"M3 AITER routing shape mismatch: {name}")
                result = loader(param, loaded_weight)
                self.loaded_routes.add(key)
                # A completed gate immediately switches back to its live
                # parameter. Protect both it and cached references to meta.
                if getattr(module, attr) is not owner:
                    bind(key)
                return result

            stack.callback(setattr, owner, "weight_loader", loader)
            owner.weight_loader = checked

        for key in self.routes:
            bind(key)

    def validate_conversion(self, w13):
        from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info

        for layer in self.pending:
            weight = layer.w13_weight
            if weight is w13 or (not weight.is_meta and weight.is_set_to(w13)):
                _validate_expert_shards(layer, get_layerwise_info(layer))
                self.pending.remove(layer)
                return
        raise RuntimeError("Unexpected M3 AITER expert conversion during checkpoint reload")

    def require_complete(self):
        if self.pending:
            raise RuntimeError(f"M3 AITER checkpoint missing {len(self.pending)} expert layer(s)")

        for key, name in self.routes.items():
            if key not in self.loaded_routes:
                raise RuntimeError(f"M3 AITER missing routing parameter: {name}")


@contextmanager
def track_expert_reload(reload, *, receiving=False, model=None):
    error = None

    def validate(w13):
        nonlocal error
        if error is not None:
            return
        try:
            reload.validate_conversion(w13)
        except Exception as exc:
            if not receiving:
                raise
            # Other ranks may still be receiving tensors in this broadcast
            # sequence. Report the first validation error at the RPC boundary
            # without retaining the traceback and its weight tensors.
            error = f"{type(exc).__name__}: {exc}"

    # NCCL calls model.load_weights between broadcasts. Core may reject a
    # copy on just the owning EP rank, even before the conversion callback.
    # Drain the rest of this RPC without writing more weights on that rank.
    # Draining is required even for a draft model without expert validation.
    routes = reload is not None and bool(reload.routes)
    stack = ExitStack()
    guard = model is not None and (receiving or routes)
    if guard:
        load = model.load_weights
        had_override = "load_weights" in vars(model)

        @wraps(load)
        def receive(*args, **kwargs):
            nonlocal error, routes
            if error is None:
                try:
                    if routes:
                        reload.guard_routes(stack)
                        routes = False
                    return load(*args, **kwargs)
                except Exception as exc:
                    if not receiving:
                        raise
                    if error is None:
                        error = f"{type(exc).__name__}: {exc}"
            return set()

        model.load_weights = receive

    token = _VALIDATE_EXPERT_CONVERSION.set(validate if reload is not None else None)
    try:
        yield
        if error is not None:
            stage = "expert validation" if reload is not None else "draft weight loading"
            raise RuntimeError(f"M3 AITER {stage} failed: {error}")
    finally:
        _VALIDATE_EXPERT_CONVERSION.reset(token)
        stack.close()
        if guard:
            if had_override:
                model.load_weights = load
            else:
                del model.load_weights


def convert(w1, w2):
    validate = _VALIDATE_EXPERT_CONVERSION.get()
    if validate is not None:
        validate(w1)
    # Core stores [all gates, all ups]; vendor OAI consumes alternating lanes.
    e, twice_n, k = w1.shape
    interleaved = w1.reshape(e, 2, twice_n // 2, k).transpose(1, 2).contiguous()
    return interleaved.reshape_as(w1), w2.contiguous()


@contextmanager
def logical_sharded_state(model):
    """Export Core's gate/up order without changing live AITER parameters."""
    weights = {}
    for layer, _ in _aiter_layers(model):
        weight = layer.w13_weight
        if weight.dtype != torch.bfloat16 or weight.ndim != 3 or weight.shape[1] % 2:
            raise ValueError("Unexpected M3 AITER W13 layout during sharded export")
        weights[weight.device, weight.data_ptr()] = weight

    def restore_order(module, state, prefix, local_metadata):
        # Core filters aliases after state_dict(). Keep tied entries tied and
        # stage only the transformed weights on CPU to avoid a second HBM copy.
        copies = {}
        for name, value in state.items():
            key = value.device, value.data_ptr()
            weight = weights.get(key)
            if weight is None:
                continue
            if value.dtype != weight.dtype or not value.is_set_to(weight):
                raise ValueError(f"Unexpected M3 AITER W13 alias: {name}")
            if key not in copies:
                e, twice_n, k = value.shape
                gates_ups = value.detach().reshape(e, twice_n // 2, 2, k).transpose(1, 2)
                copies[key] = gates_ups.to(
                    device="cpu", copy=True, memory_format=torch.contiguous_format,
                ).reshape_as(value)
            state[name] = copies[key]
        if len(copies) != len(weights):
            raise RuntimeError("Missing M3 AITER W13 in sharded state")

    handle = model.register_state_dict_post_hook(restore_order)
    try:
        yield
    finally:
        handle.remove()


def prepare():
    global _OP
    if op_disabled(OP):
        raise RuntimeError(_DISABLED)
    if _OP is not None:
        return
    from aiter.moe import aiter_moe, get_aiter_moe_config

    @torch.library.custom_op("hcu_adapter::m3_aiter_moe", mutates_args=(), device_types="cuda")
    def execute(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
                weights: torch.Tensor, ids: torch.Tensor, expert_map: torch.Tensor | None,
                global_experts: int) -> torch.Tensor:
        valid = ids >= 0
        local_ids = ids
        if expert_map is not None:
            mapping = _canonical_map(expert_map, global_experts, w1.shape[0])
            valid = valid & (ids < mapping.numel())
            local_ids = mapping[ids.clamp(0, mapping.numel() - 1).long()]
        elif global_experts not in (-1, w1.shape[0]):
            raise ValueError("M3 AITER EP requires an explicit expert map")
        valid = valid & (local_ids >= 0) & (local_ids < w1.shape[0])
        local_experts = w1.shape[0]
        topk = ids.shape[1]
        inactive_ids = local_experts + torch.arange(topk, device=ids.device)
        ids = torch.where(valid, local_ids, inactive_ids).int()
        weights = torch.where(valid, weights, 0).float()
        x = torch.where(valid.any(dim=1, keepdim=True), x, 0)
        expert_map = torch.cat((
            torch.arange(local_experts, device=ids.device, dtype=torch.int32),
            torch.full((topk,), -1, device=ids.device, dtype=torch.int32),
        ))
        global_experts = local_experts + topk
        # Explicit raw Triton solution avoids silently mixing ASM shuffled weights.
        ok, cfg = get_aiter_moe_config(x.shape[0], w1.shape[0], w1.shape[1],
            w2.shape[1], w1.shape[2], ids.shape[1], 0, x.dtype, "w16a16",
            activation="swigluoai", spec_sol_type="triton", use_shuffle=0)
        if not ok or cfg.solution_type != "triton" or cfg.need_shuffle:
            raise RuntimeError("AITER has no matching raw M3 Triton solution")
        return aiter_moe(x, w1, w2, weights, ids, cfg, activation="swigluoai",
            global_num_experts=global_experts, expert_map=expert_map,
            use_weight_shuffle=False, output_dtype=x.dtype,
            gemm1_alpha=1.702, gemm1_limit=7.0)

    @execute.register_fake
    def fake(x, w1, w2, weights, ids, expert_map, global_experts):
        return torch.empty_like(x)

    _OP = execute
    logging.getLogger("hcu.adapter").info("M3 AITER candidate: aiter.moe raw Triton solution, OAI alpha=1.702 beta=1 limit=7")


def apply(m, output, x, w1, w2, weights, ids, expert_map, global_experts):
    if _OP is None:
        raise RuntimeError("M3 AITER op not prepared")
    if x.dtype != torch.bfloat16 or w1.dtype != x.dtype or w2.dtype != x.dtype:
        raise ValueError("M3 AITER input/weight dtype mismatch")
    if m.moe_parallel_config.ep_size > 1:
        if expert_map is None or global_experts != m.num_experts:
            raise ValueError("M3 AITER EP requires an explicit expert map and global expert count")
    if expert_map is not None and expert_map.device != x.device:
        raise ValueError("M3 AITER expert map must be on the input device")
    if ids.dtype not in (torch.int32, torch.int64) or not weights.is_floating_point():
        raise ValueError("M3 AITER requires integer expert IDs and floating-point weights")
    result = _OP(x, w1, w2, weights.float(), ids, expert_map, global_experts)
    output.copy_(result)
    return output
