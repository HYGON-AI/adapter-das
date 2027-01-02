import importlib.util
import sys
from types import ModuleType, SimpleNamespace

import pytest

from hcu_adapter.bridges import sglang_minimax_push_plane as guard


@pytest.fixture
def model(tmp_path, monkeypatch):
    path = tmp_path / "minimax_probe.py"
    path.write_text(guard._KNOWN_SOURCE + '''
def precompile():
    if _uses_push_plane_fusion():
        register_fused_all_reduce_comm(max_push_size=4 * 1024 * 1024)
''')
    spec = importlib.util.spec_from_file_location("minimax_probe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.get_parallel = lambda: SimpleNamespace(
        attn_tp_size=8, tp_size=8, attn_cp_size=1, pp_size=1)
    module._is_cuda = True
    module.get_platform = lambda: SimpleNamespace(device_sm=93)
    module.is_dp_attention_enabled = lambda: False
    module.is_dense_ffn_fully_dp = lambda: False
    module.get_moe_a2a_backend = lambda: SimpleNamespace(is_none=lambda: True)
    module.register_fused_all_reduce_comm = lambda **kwargs: (_ for _ in ()).throw(
        NameError("pynvml is not defined"))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(version=SimpleNamespace(hip="6.4")))
    return module


def test_precompile_skips_unsupported_fusion_and_preserves_alias(model, monkeypatch):
    alias = model._uses_push_plane_fusion
    precompile = model.precompile
    with pytest.raises(NameError, match="pynvml"):
        precompile()
    records = []
    monkeypatch.setattr(guard.registry, "register", lambda *args, **kwargs: records.append((args, kwargs)))
    assert guard.install(model) is True
    assert guard.install(model) is False
    assert model._uses_push_plane_fusion is alias
    assert alias() is False
    assert precompile() is None
    assert model._is_cuda is True
    assert len(records) == 1
    assert records[0][1]["target"] == "minimax_probe:_uses_push_plane_fusion"


def test_cuda_keeps_original_probe(model, monkeypatch):
    monkeypatch.setattr(sys.modules["torch"].version, "hip", None)
    code = model._uses_push_plane_fusion.__code__
    assert guard.install(model) is False
    assert model._uses_push_plane_fusion.__code__ is code
    assert model._uses_push_plane_fusion() is True


def test_unknown_and_absent_probe_are_retained(model, monkeypatch):
    assert guard.install(ModuleType("old_minimax")) is False
    monkeypatch.setattr(guard.inspect, "getsource", lambda _: "def _uses_push_plane_fusion(): return True\n")
    code = model._uses_push_plane_fusion.__code__
    assert guard.install(model) is False
    assert model._uses_push_plane_fusion.__code__ is code


def test_registration_failure_keeps_probe(model, monkeypatch):
    def reject(*args, **kwargs):
        raise RuntimeError("registration failed")

    monkeypatch.setattr(guard.registry, "register", reject)
    code = model._uses_push_plane_fusion.__code__
    with pytest.raises(RuntimeError, match="registration failed"):
        guard.install(model)
    assert model._uses_push_plane_fusion.__code__ is code


def test_post_import_already_loaded(model, monkeypatch):
    from hcu_adapter.infra import post_import

    monkeypatch.setitem(sys.modules, model.__name__, model)
    monkeypatch.setattr(guard.registry, "register", lambda *args, **kwargs: None)
    post_import.on_module_loaded(model.__name__, guard.install)
    assert model.precompile() is None


def test_post_import_before_normal_import(model, tmp_path, monkeypatch):
    from importlib import import_module
    from pathlib import Path
    from hcu_adapter.infra import post_import

    (tmp_path / "minimax_probe_late.py").write_text(Path(model.__file__).read_text())
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "meta_path", [
        finder for finder in sys.meta_path if finder is not post_import._FINDER
    ])
    monkeypatch.setattr(post_import, "_PENDING", {})
    monkeypatch.setattr(post_import, "_FINDER", None)
    monkeypatch.setattr(guard.registry, "register", lambda *args, **kwargs: None)
    post_import.on_module_loaded("minimax_probe_late", guard.install)
    try:
        module = import_module("minimax_probe_late")
        assert module._uses_push_plane_fusion() is False
        assert module.precompile() is None
    finally:
        sys.modules.pop("minimax_probe_late", None)


def test_fresh_interpreter_installs_guard(model):
    import os
    import subprocess

    code = '''
import importlib.util
import sys
from types import SimpleNamespace
sys.modules["torch"] = SimpleNamespace(version=SimpleNamespace(hip="6.4"))
from hcu_adapter.bridges import sglang_minimax_push_plane as guard
guard.registry.register = lambda *args, **kwargs: None
spec = importlib.util.spec_from_file_location("minimax_child", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
alias = module._uses_push_plane_fusion
assert guard.install(module)
assert alias() is False
assert module.precompile() is None
'''
    env = dict(os.environ, HCU_ADAPTER_HOST="none", HIP_VISIBLE_DEVICES="",
               ROCR_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="")
    subprocess.run([sys.executable, "-c", code, model.__file__],
                   env=env, check=True, timeout=30)
