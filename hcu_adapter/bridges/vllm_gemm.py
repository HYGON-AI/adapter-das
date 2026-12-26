# SPDX-License-Identifier: Apache-2.0
"""Opt in to BoltOps at the HCU worker's model-load boundary."""

from functools import cache

KEY = "hcu_gemm_backend"
BACKENDS = ("auto", "boltops")


def selected(config):
    extra = getattr(config, "additional_config", None)
    choice = extra.get(KEY, "auto") if isinstance(extra, dict) else "auto"
    if choice not in BACKENDS:
        raise ValueError(f"Unknown {KEY}={choice!r}, expected {BACKENDS}")
    return choice == "boltops"


def validate(config):
    if not selected(config):
        return
    from hcu_adapter.infra.hcu_env import vllm_custom_ops_allowed
    from hcu_adapter.bridges.vllm_model_load import model_mutation_guard_unavailable_reason

    if not vllm_custom_ops_allowed():
        raise ValueError("BoltOps GEMM conflicts with VLLM_HCU_USE_CUSTOM_OPS=0")
    if getattr(config.kernel_config, "linear_backend", "auto") != "auto":
        raise ValueError("BoltOps GEMM conflicts with another --linear-backend")
    from vllm import envs

    if envs.VLLM_BATCH_INVARIANT:
        raise ValueError("BoltOps GEMM cannot guarantee batch-invariant results")
    # EngineCore repeats config validation after enabling its environment
    # cache. Only the actual load callback requires the pre-cache boundary.
    reason = model_mutation_guard_unavailable_reason(config)
    if reason:
        raise ValueError(f"BoltOps GEMM requires the HCU worker: {reason}")


@cache
def _operation():
    import torch
    from boltops.gemm import gemm_a16w16, gemm_a32w32
    from vllm.logger import init_logger

    logger = init_logger("vllm." + __name__)

    @torch.library.custom_op("hcu_adapter::boltops_linear", mutates_args=(), device_types="cuda")
    def execute(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        # Resolve the concrete row count inside the op, outside Dynamo.
        matrix = x.reshape(-1, x.shape[-1])
        op = gemm_a32w32 if x.dtype == torch.float32 else gemm_a16w16
        output = op(matrix, weight, bias=bias, dtype=x.dtype)
        if not torch.cuda.is_current_stream_capturing():
            logger.info_once("Executed BoltOps GEMM %s, dtype=%s", op.__name__, x.dtype)
        return output.view(*x.shape[:-1], weight.shape[0])

    @execute.register_fake
    def fake(x, weight, bias):
        return x.new_empty((*x.shape[:-1], weight.shape[0]))

    return torch.ops.hcu_adapter.boltops_linear.default


def _applies(context):
    return selected(context.vllm_config)


def bind(context):
    """Bind only native unquantized methods on this worker, never a global torch op."""
    from vllm.logger import init_logger
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm

    if not _applies(context):
        return
    validate(context.vllm_config)
    model = context.worker.get_model()
    methods = []
    bound = 0
    for layer in model.modules():
        method = getattr(layer, "quant_method", None)
        if type(method) is UnquantizedLinearMethod:
            if method._gemm_impl is rocm_unquantized_gemm:
                methods.append(method)
            elif method._gemm_impl is _linear:
                bound += 1
    if not methods and bound:
        return
    if not methods:
        raise RuntimeError("BoltOps GEMM requested but no native dense linear layers were found")
    _operation()  # Register once, before graph capture.
    for method in methods:
        method._gemm_impl = _linear
    init_logger("vllm." + __name__).info("Bound BoltOps GEMM to %d native dense linear layers", len(methods))


def _linear(layer, x, weight, bias):
    import torch
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm

    if (not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16, torch.float32)
            or weight.dtype != x.dtype or x.ndim < 2 or weight.ndim != 2
            or (bias is not None and (bias.ndim != 1 or bias.dtype != x.dtype))):
        return rocm_unquantized_gemm(layer, x, weight, bias)
    return torch.ops.hcu_adapter.boltops_linear.default(x, weight, bias)


def register():
    from hcu_adapter.bridges.vllm_model_load import register_post_model_load

    register_post_model_load("hcu_boltops_linear", bind, applies_to=_applies)
