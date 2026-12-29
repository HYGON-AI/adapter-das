# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Single-CTA moe_align selection on a HIP build (sglang v1.0.1).

Regression guard for ``hcu_adapter.bridges._sglang.moe_align_single_cta``: the
v1.0.1 runner picks ``moe_align_single_cta`` wherever ``is_cuda()`` holds,
which the platform seam answers True on HCU, while the JIT compiles that kernel
with ``-DUSE_ROCM`` and its source keeps ``run_single_cta`` under
``#ifndef USE_ROCM``. Qwen3-30B-A3B died at graph capture on the resulting
build error (nightly 2026-12-20, L2, run 50575608734). The entry module is
rebuilt here over a fake torch and a throwaway package whose kernel source is
written out inline (no sglang package, no torch): the selection answers None
on a HIP build, keeps every upstream answer on a CUDA build, is left alone on a
tree without the fast path or one that compiles the kernel for ROCm too, and
raises when the contract moved.

Run: HCU_ADAPTER_HOST=none python -m pytest -q tests/adapter/test_moe_align_single_cta.py
"""
import __future__
import ast
import functools
import logging
import operator
import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

from hcu_adapter.bridges._sglang import moe_align_single_cta
from hcu_adapter.infra import registry

_ROOT = Path(__file__).resolve().parents[2]
_SOURCE, _RUNNER = moe_align_single_cta._SOURCE, moe_align_single_cta._RUNNER
_NAME, _MARKER = moe_align_single_cta._NAME, moe_align_single_cta._MARKER
_KERNEL_REL = moe_align_single_cta._KERNEL.as_posix()

# jit/csrc/moe/moe_align_kernel.cu, v1.0.1 lines 49-130 and 628-668, cut down
# to its guards: the single-CTA kernel and its entry both sit under
# #ifndef USE_ROCM, so a ROCm build has neither.
_CUDA_ONLY = """\
#include <sgl_kernel/tensor.h>
template <typename scalar_t, bool kWrite, bool kMap, bool kPad>
__global__ void moe_align_block_size_kernel() {}
#ifndef USE_ROCM
template <typename scalar_t, bool kWrite, bool kMap, bool kPad>
__global__ void moe_align_single_cta_kernel() {}
#endif
template <typename scalar_t>
struct MoeAlignBlockSizeKernel {
  static void run() {}
#ifndef USE_ROCM
  static void run_single_cta() {
    moe::moe_align_single_cta_kernel<scalar_t, false, false, false>();
  }
#endif
};
"""
# Trees that build the single-CTA kernel for ROCm too: upstream self-healed,
# with the guard gone or with a ROCm branch of its own.
_FOR_ROCM_TOO = _CUDA_ONLY.replace("#ifndef USE_ROCM\n", "").replace("#endif\n", "")
_FOR_ROCM_IN_ELSE = _CUDA_ONLY.replace(
    "__global__ void moe_align_single_cta_kernel() {}\n#endif",
    "__global__ void moe_align_single_cta_kernel() {}\n#else\n"
    "__global__ void moe_align_single_cta_kernel() {}\n#endif",
).replace(
    "  }\n#endif\n};\n",
    "  }\n#else\n  static void run_single_cta() {}\n#endif\n};\n",
)


def _torch(hip):
    torch = types.ModuleType("torch")
    torch.version = types.SimpleNamespace(hip=hip)
    return torch


def select_single_cta_threads(num_assignments, num_buckets, *, device_index=None, **kwargs):
    """Upstream's selection, as the entry module has it: one block fits."""
    return 128


def _package(tmp_path, kernel):
    """A throwaway sglang package with the entry module's kernel source."""
    kernels = tmp_path / "sglang" / "kernels"
    for rel in ("ops/moe", "jit/csrc/moe"):
        (kernels / rel).mkdir(parents=True, exist_ok=True)
    (kernels / _KERNEL_REL).write_text(kernel, encoding="utf-8")
    entry_file = kernels / "ops" / "moe" / "moe_align.py"
    entry_file.write_text("", encoding="utf-8")
    return entry_file


def _entry(tmp_path, kernel=_CUDA_ONLY, hip="6.4"):
    """The entry module over ``kernel``; its selection answers 128."""
    module = types.ModuleType("hcu_test_moe_align_entry")
    module.__file__ = str(_package(tmp_path, kernel))
    module.torch = _torch(hip)
    module.select_single_cta_threads = select_single_cta_threads
    module.moe_align_single_cta = lambda *args, **kwargs: None
    return module


@pytest.fixture(autouse=True)
def _own_registry(monkeypatch):
    monkeypatch.setattr(registry, "_RECORDS", {})
    monkeypatch.setattr(registry, "_BOUND", {})


def test_the_selection_answers_none_on_a_hip_build(tmp_path):
    module = _entry(tmp_path)
    assert module.select_single_cta_threads(8, 129) == 128  # what the runner reads as "fits"

    moe_align_single_cta._bind(module)

    assert module.select_single_cta_threads(8, 129) is None
    assert getattr(module.select_single_cta_threads, _MARKER, False)
    assert module.select_single_cta_threads.__name__ == _NAME


def test_a_cuda_build_keeps_the_upstream_answer_and_arguments(tmp_path):
    module = _entry(tmp_path, hip=None)
    seen = []

    def select(*args, **kwargs):
        seen.append((args, kwargs))
        return 256

    module.select_single_cta_threads = select
    moe_align_single_cta._bind(module)

    assert module.select_single_cta_threads(8, 129, device_index=0, sorted_ids_to_pad=512) == 256
    assert seen == [((8, 129), {"device_index": 0, "sorted_ids_to_pad": 512})]


def test_a_tree_without_the_single_cta_path_is_left_alone():
    module = types.ModuleType("hcu_test_moe_align_entry")
    module.torch = _torch("6.4")

    moe_align_single_cta._bind(module)

    assert registry._BOUND == {}
    assert registry.get("platform_detect") is None


@pytest.mark.parametrize("kernel", [_FOR_ROCM_TOO, _FOR_ROCM_IN_ELSE], ids=["unguarded", "rocm-else"])
def test_a_tree_that_compiles_the_kernel_for_rocm_too_is_left_alone(tmp_path, caplog, kernel):
    caplog.set_level(logging.INFO, logger="hcu.adapter")
    module = _entry(tmp_path, kernel)
    upstream = module.select_single_cta_threads

    moe_align_single_cta._bind(module)

    assert module.select_single_cta_threads is upstream
    assert upstream(8, 129) == 128
    assert registry._BOUND == {}
    assert "self-healed" in caplog.text


def test_a_kernel_source_without_the_entry_raises(tmp_path):
    module = _entry(tmp_path, "struct MoeAlignBlockSizeKernel {};\n")
    upstream = module.select_single_cta_threads

    with pytest.raises(RuntimeError, match="not in the kernel source"):
        moe_align_single_cta._bind(module)

    assert module.select_single_cta_threads is upstream
    assert registry._BOUND == {}


@pytest.mark.parametrize("kernel", [_FOR_ROCM_TOO, _FOR_ROCM_IN_ELSE], ids=["unguarded", "rocm-else"])
def test_a_self_healed_fixture_states_its_own_form(kernel):
    """Guards the fixtures themselves: a ``replace`` that stopped matching would
    hand the self-healed cases v1.0.1's form, and they would pass for the wrong
    reason (the bind below would be the rebind, not the skip)."""
    assert kernel != _CUDA_ONLY
    assert "static void run_single_cta()" in kernel
    assert "moe_align_single_cta_kernel() {}" in kernel
    assert ("#else" in kernel) == (kernel is _FOR_ROCM_IN_ELSE)


def test_a_kernel_source_outside_the_package_raises(tmp_path):
    module = _entry(tmp_path)
    module.__file__ = None

    with pytest.raises(RuntimeError, match="no file"):
        moe_align_single_cta._bind(module)


@pytest.mark.parametrize(
    "change",
    [
        lambda m: setattr(m, _NAME, functools.partial(m.select_single_cta_threads)),
        lambda m: delattr(m, "moe_align_single_cta"),
        lambda m: setattr(m, "torch", types.SimpleNamespace(version=types.SimpleNamespace(hip=None))),
    ],
    ids=["selection-not-plain", "entry-gone", "torch-not-a-module"],
)
def test_a_changed_contract_raises(tmp_path, change):
    module = _entry(tmp_path)
    change(module)
    select = module.select_single_cta_threads

    with pytest.raises(RuntimeError, match="upstream changed"):
        moe_align_single_cta._bind(module)

    assert module.select_single_cta_threads is select
    assert registry._BOUND == {}


def test_a_second_bind_keeps_the_bound_selection(tmp_path):
    module = _entry(tmp_path)
    moe_align_single_cta._bind(module)
    bound = module.select_single_cta_threads

    moe_align_single_cta._bind(module)

    assert module.select_single_cta_threads is bound
    assert list(registry._BOUND) == [moe_align_single_cta._TARGET]


def test_the_registry_record_names_the_selection(tmp_path):
    module = _entry(tmp_path)
    moe_align_single_cta._bind(module)

    record = registry.get("platform_detect")
    assert record["target"] == "sglang.kernels.ops.moe.moe_align:select_single_cta_threads"
    assert record["mechanism"] == registry.MECH_REBIND
    assert record["impl"] == _NAME


def test_the_runners_copy_taken_before_the_bind_is_replaced(tmp_path, monkeypatch):
    module = _entry(tmp_path)
    monkeypatch.setitem(sys.modules, _SOURCE, module)
    runner = types.ModuleType("hcu_test_moe_align_runner")
    runner.select_single_cta_threads = module.select_single_cta_threads  # imported by value
    runner.select_single_cta_threads.__module__ = _SOURCE

    moe_align_single_cta._bind_runner(runner)

    assert runner.select_single_cta_threads is module.select_single_cta_threads
    assert runner.select_single_cta_threads(8, 129) is None
    assert list(registry._BOUND) == [moe_align_single_cta._TARGET]


def test_the_runners_copy_taken_after_the_bind_is_already_bound(tmp_path):
    module = _entry(tmp_path)
    moe_align_single_cta._bind(module)
    runner = types.ModuleType("hcu_test_moe_align_runner")
    runner.select_single_cta_threads = module.select_single_cta_threads

    moe_align_single_cta._bind_runner(runner)  # nothing left to do, nothing raised

    assert runner.select_single_cta_threads is module.select_single_cta_threads


def test_a_runner_that_no_longer_copies_the_selection_raises(tmp_path):
    runner = types.ModuleType("hcu_test_moe_align_runner")
    runner.select_single_cta_threads = lambda *args, **kwargs: 128

    with pytest.raises(RuntimeError, match="no longer comes from"):
        moe_align_single_cta._bind_runner(runner)

    assert registry._BOUND == {}


def test_the_bootstrap_chain_installs_it():
    chain = (_ROOT / "hcu_adapter" / "bridges" / "sglang_bootstrap_fixes.py").read_text(encoding="utf-8")
    assert "moe_align_single_cta.install()" in chain


# The install() wiring runs in a fresh interpreter over a throwaway package on
# disk: the post-import watch must fire for plain ``import`` statements (how
# upstream loads the modules) and at once for modules that are already loaded,
# and the runner's by-value copy must end up the bound selection.
_ENTRY_SOURCE = textwrap.dedent("""
    import torch


    def select_single_cta_threads(num_assignments, num_buckets, *, device_index=None):
        return 128


    def moe_align_single_cta(*args, **kwargs):
        if {unbuilt}:
            raise AssertionError("the single-CTA kernel does not build on a HIP build")
        return "single"


    def moe_align_block_size(*args, **kwargs):
        return "general"
""")
_RUNNER_SOURCE = textwrap.dedent("""
    import torch
    from sglang.kernels.ops.moe import moe_align_block_size as sgl_moe_align_block_size

    _is_cuda = True  # what the platform seam answers on HCU
    if _is_cuda:
        from sglang.kernels.ops.moe.moe_align import (
            moe_align_single_cta,
            select_single_cta_threads,
        )


    def route(num_assignments, num_buckets):
        threads = select_single_cta_threads(num_assignments, num_buckets)
        if threads is not None:
            return moe_align_single_cta()
        sgl_moe_align_block_size()
        return "general"
""")
_INIT_SOURCE = "from .moe_align import moe_align_block_size\n"
_TORCH_SOURCE = textwrap.dedent("""
    import types

    version = types.SimpleNamespace(hip={hip!r})
""")

_WIRING = """
import sys
sys.path.insert(0, {root!r})
sys.path.insert(0, {package_parent!r})
from hcu_adapter.bridges._sglang import moe_align_single_cta
{body}
import sglang.kernels.ops.moe.moe_align as entry
import sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size as runner
select = entry.select_single_cta_threads
assert entry.__file__ == {entry_file!r}, entry.__file__
assert getattr(select, {marker!r}, False) == {bound!r}, "selection bound state"
assert runner.select_single_cta_threads is select
assert runner.route(8, 129) == {route!r}, runner.route(8, 129)
answer = select(8, 129)
assert (answer is None) == {none!r} and answer == {answer!r}, answer
from hcu_adapter.infra import registry
assert {bound!r} == ({target!r} in registry._BOUND)
print("OK")
"""


def _run_wiring(tmp_path, body, kernel=_CUDA_ONLY, hip="6.4"):
    from hcu_adapter.infra import bootstrap

    packages = (
        "sglang", "sglang/kernels", "sglang/kernels/ops", "sglang/kernels/ops/moe",
        "sglang/srt", "sglang/srt/layers", "sglang/srt/layers/moe",
        "sglang/srt/layers/moe/moe_runner", "sglang/srt/layers/moe/moe_runner/triton_utils",
    )
    for package in packages:
        (tmp_path / package).mkdir(parents=True)
        (tmp_path / package / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "torch").mkdir()
    (tmp_path / "torch" / "__init__.py").write_text(_TORCH_SOURCE.format(hip=hip), encoding="utf-8")
    (tmp_path / "sglang" / "kernels" / "ops" / "moe" / "__init__.py").write_text(_INIT_SOURCE, encoding="utf-8")
    entry_file = _package(tmp_path, kernel)
    # v1.0.1's kernel is not compiled for ROCm: its entry fails on a HIP build
    # and on no other; a self-healed tree's entry builds everywhere.
    entry_file.write_text(
        _ENTRY_SOURCE.format(unbuilt="torch.version.hip is not None" if kernel is _CUDA_ONLY else "False"),
        encoding="utf-8",
    )
    (tmp_path / "sglang" / "srt" / "layers" / "moe" / "moe_runner" / "triton_utils" / "moe_align_block_size.py").write_text(
        _RUNNER_SOURCE, encoding="utf-8"
    )
    # The bind does not look at the build: a CUDA build gets the same wrapper,
    # which hands every call to upstream's selection.
    bound = kernel is _CUDA_ONLY
    takes_single = not bound or hip is None
    code = _WIRING.format(
        root=str(_ROOT), package_parent=str(tmp_path), entry_file=str(entry_file),
        marker=_MARKER, target=moe_align_single_cta._TARGET,
        bound=bound, route="single" if takes_single else "general",
        none=not takes_single, answer=128 if takes_single else None,
        body=textwrap.dedent(body),
    )
    # A child of the GPU lane inherits HCU_ADAPTER_HOST and the active-host
    # mark: its sitecustomize would install the adapter and import the image's
    # own sglang, and the `import sglang` below is then that package (see
    # test_jit_act_vec_width.py). Hand the child no host.
    env = dict(os.environ)
    for name in (bootstrap.HOST_ENV, bootstrap.ACTIVE_HOST_ENV):
        env.pop(name, None)
    result = subprocess.run(
        [sys.executable, "-I", "-X", "utf8", "-c", code],
        cwd=_ROOT, env=env, capture_output=True, text=True, encoding="utf-8", timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK" in result.stdout


def test_install_binds_the_entry_before_the_runner_copies_it(tmp_path):
    _run_wiring(tmp_path, """
        moe_align_single_cta.install()
    """)


def test_install_binds_modules_that_are_already_loaded(tmp_path):
    _run_wiring(tmp_path, """
        import sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size
        moe_align_single_cta.install()
    """)


def test_install_leaves_a_cuda_build_alone(tmp_path):
    _run_wiring(tmp_path, """
        moe_align_single_cta.install()
    """, hip=None)


def test_install_leaves_a_self_healed_tree_alone(tmp_path):
    _run_wiring(tmp_path, """
        moe_align_single_cta.install()
    """, kernel=_FOR_ROCM_TOO)


@pytest.mark.skipif(
    not os.environ.get("HCU_TEST_SGLANG_TREE"),
    reason="set HCU_TEST_SGLANG_TREE to a checkout of an upstream tag",
)
def test_the_real_tree_runner_takes_the_general_kernel_on_a_hip_build(monkeypatch):
    """HCU_TEST_SGLANG_TREE=<v1.0.0 or v1.0.1 checkout>: the selection and the
    runner function compiled from the real files over fake tensors. v1.0.1:
    where ``is_cuda()`` holds the runner selects the single-CTA kernel (the
    nightly failure); a runner that copied the selection by value is pointed at
    the bound one the moment it loads and takes the general kernel, as
    upstream's ROCm build does, and a CUDA build is unchanged. v1.0.0 has no
    single-CTA path."""
    tree = Path(os.environ["HCU_TEST_SGLANG_TREE"]) / "python" / "sglang"
    entry_file = tree / "kernels" / "ops" / "moe" / "moe_align.py"
    runner_file = tree / "srt" / "layers" / "moe" / "moe_runner" / "triton_utils" / "moe_align_block_size.py"
    kernel = tree / "kernels" / _KERNEL_REL

    def compile_from(path, name):
        node = next(n for n in ast.parse(path.read_text(encoding="utf-8")).body
                    if isinstance(n, ast.FunctionDef) and n.name == name)
        return compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec",
                       flags=__future__.annotations.compiler_flag, dont_inherit=True)

    try:
        select_code = compile_from(entry_file, _NAME)
    except StopIteration:
        assert _NAME not in runner_file.read_text(encoding="utf-8")  # v0.5.22..v1.0.0: no fast path anywhere
        return
    entry = types.ModuleType(_SOURCE)
    entry.__file__ = str(entry_file)
    entry.__dict__.update(torch=_torch("6.4"), _cta_limits=lambda index: (64, 1024), index=operator.index)
    exec(select_code, entry.__dict__)
    exec(compile_from(entry_file, moe_align_single_cta._ENTRY), entry.__dict__)  # never called here: the runner's is a stand-in
    monkeypatch.setitem(sys.modules, _SOURCE, entry)

    calls = []

    class Tensor:
        def __init__(self, numel):
            self._numel = numel

        def numel(self):
            return self._numel

        def get_device(self):
            return 0

        device = "cuda"

    fake_torch = types.SimpleNamespace(
        int32="int32",
        empty=lambda shape, dtype=None, device=None: Tensor(1),
    )
    runner = types.ModuleType("hcu_test_real_moe_align_runner")
    runner.__dict__.update(
        torch=fake_torch,
        triton=types.SimpleNamespace(cdiv=lambda a, b: -(-a // b)),
        _SGLANG_EXPERIMENTAL_LORA_OPTI=False,
        _is_cuda=True,  # what the platform seam answers on HCU
        SMALL_NUMEL_LIMIT=64,
        select_single_cta_threads=entry.select_single_cta_threads,  # imported by value
        moe_align_single_cta=lambda *args, **kwargs: calls.append("single"),
        moe_align_small_numel=lambda *args, **kwargs: calls.append("small"),
        sgl_moe_align_block_size=lambda *args, **kwargs: calls.append("general"),
    )
    exec(compile_from(runner_file, "moe_align_block_size"), runner.__dict__)

    def route(numel):
        del calls[:]
        runner.moe_align_block_size(Tensor(numel), 64, 128)
        return list(calls)

    assert route(100) == ["single"]  # 100 assignments in 129 buckets fit one block: the build that failed

    moe_align_single_cta._bind(entry)

    assert moe_align_single_cta._compiled_without_rocm(kernel) is True
    assert route(100) == ["single"]  # the runner's copy was taken before the bind: still upstream's selection
    moe_align_single_cta._bind_runner(runner)  # what the watch does the moment such a runner loads
    assert runner.select_single_cta_threads is entry.select_single_cta_threads
    assert route(100) == ["general"]  # as upstream's ROCm build routes it
    assert route(8) == ["small"]  # the Triton small-batch kernel is not this bridge's business

    entry.torch = _torch(None)
    assert route(100) == ["single"]  # a CUDA build keeps upstream's choice
