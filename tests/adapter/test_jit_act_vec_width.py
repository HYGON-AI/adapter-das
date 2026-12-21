# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""JIT act-and-mul vector-width gate on a HIP arch (sglang v1.0.1).

Regression guard for ``hcu_adapter.bridges._sglang.jit_act_vec_width``: the
v1.0.1 gate reads ``current_arch().cuda.max_vec_bytes`` and the adapter keeps
the kernel layer's HIP truth, so ``.cuda`` is None on HCU and every
``silu_and_mul`` died with ``AttributeError`` (nightly 2026-12-19, L1.5
kernels segment, test_original_dense_mlp). The host module is rebuilt here
from the upstream source of both tags over fake arch objects (no sglang
package, no torch): the gate is rebound for the v1.0.1 form, answers exactly
what upstream answers wherever a CUDA arch is present, and leaves the v1.0.0
capability form, a self-healed arch-neutral form and a tree without the gate
untouched. A third form raises.

Run: HCU_ADAPTER_HOST=none python -m pytest -q tests/adapter/test_jit_act_vec_width.py
"""
import __future__
import ast
import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

from hcu_adapter.bridges._sglang import jit_act_vec_width
from hcu_adapter.infra import registry

_ROOT = Path(__file__).resolve().parents[2]
_GATE = "_jit_act_supported"

# srt/layers/activation.py, v1.0.1 lines 67-71 (module level).
_V101_GATE = """
def _jit_act_supported(out: torch.Tensor) -> bool:
    global _jit_act_max_vec_bytes
    if _jit_act_max_vec_bytes is None:
        _jit_act_max_vec_bytes = current_arch().cuda.max_vec_bytes
    return out.shape[-1] % (_jit_act_max_vec_bytes // out.dtype.itemsize) == 0
"""
# srt/layers/activation.py, v1.0.0 lines 85-90 (nested under `if _is_cuda:`).
_V100_GATE = """
def _jit_act_supported(out: torch.Tensor) -> bool:
    global _jit_act_max_vec_bytes
    if _jit_act_max_vec_bytes is None:
        major, _ = torch.cuda.get_device_capability()
        _jit_act_max_vec_bytes = 32 if major >= 10 else 16
    return out.shape[-1] % (_jit_act_max_vec_bytes // out.dtype.itemsize) == 0
"""
_NEUTRAL_GATE = """
def _jit_act_supported(out: torch.Tensor) -> bool:
    global _jit_act_max_vec_bytes
    if _jit_act_max_vec_bytes is None:
        _jit_act_max_vec_bytes = current_arch().max_vec_bytes
    return out.shape[-1] % (_jit_act_max_vec_bytes // out.dtype.itemsize) == 0
"""
_THIRD_GATE = """
def _jit_act_supported(out: torch.Tensor) -> bool:
    global _jit_act_max_vec_bytes
    if _jit_act_max_vec_bytes is None:
        _jit_act_max_vec_bytes = current_arch().cuda.max_vec_bytes if is_cuda() else 16
    return out.shape[-1] % (_jit_act_max_vec_bytes // out.dtype.itemsize) == 0
"""
# srt/layers/activation.py, v1.0.1 lines 93-98: the only caller of the gate.
_ACT_AND_MUL = """
def _act_and_mul(jit_fn, sgl_fn, input: torch.Tensor, out=None) -> torch.Tensor:
    if out is None:
        out = input.new_empty(*input.shape[:-1], input.shape[-1] // 2)
    (jit_fn if _jit_act_supported(out) else sgl_fn)(input, out)
    return out
"""


class _Arch:
    """DeviceArch: 16-byte vectors, neither platform narrow is set."""

    cuda = None
    hip = None

    @property
    def max_vec_bytes(self):
        return 16


class _CudaArch(_Arch):
    """CudaArch: ``.cuda`` is itself; 32-byte vectors from SM100 on."""

    def __init__(self, major):
        self.major = major

    @property
    def cuda(self):
        return self

    @property
    def max_vec_bytes(self):
        return 32 if self.major >= 10 else 16


class _HipArch(_Arch):
    """HipArch: upstream overrides nothing, so the base 16 bytes."""

    @property
    def hip(self):
        return self


class _Out:
    def __init__(self, hidden, itemsize=2):
        self.shape = (2, hidden)
        self.dtype = types.SimpleNamespace(itemsize=itemsize)


class _Input:
    """The tail ``_act_and_mul`` reads: shape + ``new_empty`` for the output."""

    def __init__(self, hidden, itemsize=2):
        self.shape = (2, 2 * hidden)
        self._itemsize = itemsize

    def new_empty(self, *shape):
        return _Out(shape[-1], self._itemsize)


def _host(gate, arch=_HipArch, extra=()):
    """A module carrying ``gate`` at module level over its own globals."""
    module = types.ModuleType("hcu_test_activation_host")
    module.__dict__.update(
        torch=types.SimpleNamespace(Tensor=object),  # the annotation only
        _jit_act_max_vec_bytes=None,
        current_arch=arch,
        is_cuda=lambda: True,
    )
    source = textwrap.dedent(gate) + "".join(textwrap.dedent(part) for part in extra)
    exec(compile(source, "<upstream srt/layers/activation.py>", "exec"), module.__dict__)
    return module


@pytest.fixture(autouse=True)
def _own_registry(monkeypatch):
    monkeypatch.setattr(registry, "_RECORDS", {})
    monkeypatch.setattr(registry, "_BOUND", {})


# upstream's own table (test/registered/unit/layers/test_activation_jit_vector_gate.py)
_UPSTREAM_TABLE = (
    ((8, 0), 1368, 2, True),
    ((9, 0), 1368, 2, True),
    ((9, 0), 1364, 2, False),
    ((9, 0), 1364, 4, True),
    ((10, 0), 1368, 2, False),
    ((12, 0), 1368, 2, False),
    ((10, 0), 1376, 2, True),
    ((10, 0), 1364, 4, False),
    ((12, 1), 1368, 4, True),
)


def test_the_v1_0_1_gate_stops_dereferencing_the_cuda_arch_on_hcu():
    host = _host(_V101_GATE)
    with pytest.raises(AttributeError, match="NoneType.*max_vec_bytes"):
        host._jit_act_supported(_Out(1368))  # the nightly failure

    jit_act_vec_width._bind(host)

    assert host._jit_act_supported(_Out(1368)) is True  # 1368 * 2B fills 16B vectors
    assert host._jit_act_supported(_Out(1364)) is False
    assert host._jit_act_supported(_Out(1364, itemsize=4)) is True


@pytest.mark.parametrize("capability, hidden, itemsize, expected", _UPSTREAM_TABLE)
def test_a_cuda_arch_keeps_every_upstream_answer(capability, hidden, itemsize, expected):
    host = _host(_V101_GATE, arch=lambda: _CudaArch(capability[0]))
    upstream = host._jit_act_supported
    assert upstream(_Out(hidden, itemsize)) is expected  # the control really is a CUDA arch

    jit_act_vec_width._bind(host)

    host._jit_act_max_vec_bytes = None  # read the width again
    assert host._jit_act_supported(_Out(hidden, itemsize)) is expected
    assert host._jit_act_max_vec_bytes == (32 if capability[0] >= 10 else 16)


def test_the_width_cache_stays_the_host_module_global():
    host = _host(_V101_GATE)
    jit_act_vec_width._bind(host)

    assert host._jit_act_supported(_Out(1368)) is True
    assert host._jit_act_max_vec_bytes == 16  # cached where upstream caches it

    host.current_arch = lambda: _CudaArch(10)
    host._jit_act_supported(_Out(1368))  # cached: the arch is not asked again
    host._jit_act_max_vec_bytes = None
    assert host._jit_act_supported(_Out(1368)) is False  # 32B vectors: 1368 * 2B leaves a remainder
    assert host._jit_act_max_vec_bytes == 32


def test_act_and_mul_reaches_the_rebound_gate():
    host = _host(_V101_GATE, extra=(_ACT_AND_MUL,))
    jit_act_vec_width._bind(host)
    calls = []

    host._act_and_mul(lambda i, o: calls.append("jit"), lambda i, o: calls.append("sgl"), _Input(1368))
    host._act_and_mul(lambda i, o: calls.append("jit"), lambda i, o: calls.append("sgl"), _Input(1364))

    assert calls == ["jit", "sgl"]  # aligned hidden size takes the JIT face, as upstream routes it


def test_the_v1_0_0_capability_form_is_left_alone():
    host = _host(_V100_GATE)
    upstream = host._jit_act_supported

    jit_act_vec_width._bind(host)

    assert host._jit_act_supported is upstream
    assert registry.get("platform_detect") is None


def test_an_arch_neutral_gate_is_left_alone():
    host = _host(_NEUTRAL_GATE)
    upstream = host._jit_act_supported

    jit_act_vec_width._bind(host)

    assert host._jit_act_supported is upstream
    assert upstream(_Out(1368)) is True  # and it already answers on a HIP arch
    assert registry.get("platform_detect") is None


def test_a_third_form_raises():
    host = _host(_THIRD_GATE)
    upstream = host._jit_act_supported

    with pytest.raises(RuntimeError, match="contract changed"):
        jit_act_vec_width._bind(host)

    assert host._jit_act_supported is upstream
    assert registry.get("platform_detect") is None


def test_a_tree_without_the_gate_is_left_alone():
    jit_act_vec_width._bind(types.ModuleType("hcu_test_activation_host"))

    assert registry.get("platform_detect") is None


def test_a_second_bind_keeps_the_bound_gate():
    host = _host(_V101_GATE)
    jit_act_vec_width._bind(host)
    bound = host._jit_act_supported

    jit_act_vec_width._bind(host)

    assert host._jit_act_supported is bound
    assert list(registry._BOUND) == [jit_act_vec_width._TARGET]


def test_the_registry_record_names_the_gate():
    host = _host(_V101_GATE)
    jit_act_vec_width._bind(host)

    record = registry.get("platform_detect")
    assert record["target"] == "sglang.srt.layers.activation:_jit_act_supported"
    assert record["mechanism"] == registry.MECH_REBIND
    assert record["impl"] == "_jit_act_supported"


def test_the_bootstrap_chain_installs_it():
    chain = (_ROOT / "hcu_adapter" / "bridges" / "sglang_bootstrap_fixes.py").read_text(encoding="utf-8")
    assert "jit_act_vec_width.install()" in chain


# The install() wiring runs in a fresh interpreter over a throwaway package on
# disk whose ``sglang.srt.layers.activation`` carries the v1.0.1 gate: the
# post-import watch must fire for a plain ``import`` statement (how upstream
# loads the module) and at once for a module that is already loaded.
_FAKE_PACKAGE = textwrap.dedent("""
    from __future__ import annotations


    class DeviceArch:
        cuda = None
        hip = None

        @property
        def max_vec_bytes(self):
            return 16


    class HipArch(DeviceArch):
        @property
        def hip(self):
            return self


    def current_arch():
        return HipArch()


""") + textwrap.dedent(_V101_GATE) + textwrap.dedent("""

    def probe():
        out1368 = type("Out", (), {"shape": (2, 1368), "dtype": type("D", (), {"itemsize": 2})()})()
        out1364 = type("Out", (), {"shape": (2, 1364), "dtype": type("D", (), {"itemsize": 2})()})()
        return _jit_act_supported(out1368), _jit_act_supported(out1364), _jit_act_max_vec_bytes
""")

_WIRING = """
import sys
sys.path.insert(0, {root!r})
sys.path.insert(0, {package_parent!r})
from hcu_adapter.bridges._sglang import jit_act_vec_width
{body}
gate = activation._jit_act_supported
assert activation.__file__ == {module_file!r}, activation.__file__
assert getattr(gate, {marker!r}, False), "gate not rebound"
assert activation.probe() == (True, False, 16), activation.probe()
from hcu_adapter.infra import registry
assert registry.get("platform_detect")[{record_key!r}] == {target!r}
print("OK")
"""


def _run_wiring(tmp_path, body):
    from hcu_adapter.infra import bootstrap

    for package in ("sglang", "sglang/srt", "sglang/srt/layers"):
        (tmp_path / package).mkdir(parents=True)
        (tmp_path / package / "__init__.py").write_text("", encoding="utf-8")
    module_file = tmp_path / "sglang" / "srt" / "layers" / "activation.py"
    module_file.write_text(_FAKE_PACKAGE, encoding="utf-8")
    code = _WIRING.format(
        root=str(_ROOT), package_parent=str(tmp_path), module_file=str(module_file),
        marker=jit_act_vec_width._MARKER, target=jit_act_vec_width._TARGET,
        record_key="target",
        body=textwrap.dedent(body),
    )
    # A child of the GPU lane inherits HCU_ADAPTER_HOST and the active-host
    # mark: its sitecustomize would install the adapter and import the image's
    # own sglang, and the `import sglang` below is then that package (L1 run
    # 50549399226: "gate not rebound" on the 1.0.0 wheel). Hand the child no
    # host, as test_sglang_cpu_worker does.
    env = dict(os.environ)
    for name in (bootstrap.HOST_ENV, bootstrap.ACTIVE_HOST_ENV):
        env.pop(name, None)
    result = subprocess.run(
        [sys.executable, "-I", "-X", "utf8", "-c", code],
        cwd=_ROOT, env=env, capture_output=True, text=True, encoding="utf-8", timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK" in result.stdout


def test_install_binds_the_module_upstream_loads_with_a_plain_import(tmp_path):
    _run_wiring(tmp_path, """
        jit_act_vec_width.install()
        import sglang.srt.layers.activation as activation
    """)


def test_install_binds_a_module_that_is_already_loaded(tmp_path):
    _run_wiring(tmp_path, """
        import sglang.srt.layers.activation as activation
        jit_act_vec_width.install()
    """)


@pytest.mark.skipif(
    not os.environ.get("HCU_TEST_SGLANG_TREE"),
    reason="set HCU_TEST_SGLANG_TREE to a checkout of an upstream tag",
)
def test_the_real_tree_gate_is_one_of_the_two_known_forms():
    """HCU_TEST_SGLANG_TREE=<v1.0.0 or v1.0.1 checkout>: the gate compiled from
    the real file is rebound (v1.0.1) or recognised and left alone (v1.0.0)."""
    path = Path(os.environ["HCU_TEST_SGLANG_TREE"]) / "python/sglang/srt/layers/activation.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == _GATE
    )
    module = types.ModuleType("hcu_test_real_tree_activation")
    module.__dict__.update(_jit_act_max_vec_bytes=None, current_arch=_HipArch)
    module.__dict__["torch"] = types.SimpleNamespace(Tensor=object)
    exec(
        compile(
            ast.Module(body=[function], type_ignores=[]), str(path), "exec",
            flags=__future__.annotations.compiler_flag, dont_inherit=True,
        ),
        module.__dict__,
    )
    names = frozenset(module._jit_act_supported.__code__.co_names)

    jit_act_vec_width._bind(module)

    if "get_device_capability" in names:
        assert not getattr(module._jit_act_supported, jit_act_vec_width._MARKER, False)
    else:
        assert names == jit_act_vec_width._V101_NAMES
        assert module._jit_act_supported(_Out(1368)) is True
