import ast
import inspect
from textwrap import dedent
from types import FunctionType

from hcu_adapter.infra import registry


_KNOWN_SOURCE = '''def _uses_push_plane_fusion() -> bool:
    """Fuse each TP boundary into one push-plane kernel (cluster launch: SM90+)."""
    parallel = get_parallel()
    return bool(
        _is_cuda
        and get_platform().device_sm >= 90
        and parallel.attn_tp_size == parallel.tp_size
        and parallel.attn_cp_size == 1
        and parallel.pp_size == 1
        and not is_dp_attention_enabled()
        and not is_dense_ffn_fully_dp()
        and get_moe_a2a_backend().is_none()
    )
'''
_KNOWN_AST = ast.dump(ast.parse(_KNOWN_SOURCE), include_attributes=False)


def _unavailable():
    return False


def install(module):
    import torch

    if torch.version.hip is None:
        return False
    probe = getattr(module, "_uses_push_plane_fusion", None)
    if not isinstance(probe, FunctionType) or probe.__code__ is _unavailable.__code__:
        return False
    if (probe.__closure__ is not None or probe.__defaults__ is not None
            or probe.__kwdefaults__ is not None):
        return False
    try:
        if inspect.signature(probe, follow_wrapped=False).parameters:
            return False
        source = dedent(inspect.getsource(probe))
        if ast.dump(ast.parse(source), include_attributes=False) != _KNOWN_AST:
            return False
    except (OSError, TypeError, ValueError, SyntaxError):
        return False
    registry.register(
        "platform_detect", probe,
        target=f"{module.__name__}:_uses_push_plane_fusion",
        mechanism=registry.MECH_REBIND,
        detail="MiniMax SM90 cluster-launch fusion is unavailable on physical HIP",
    )
    probe.__code__ = _unavailable.__code__
    return True
