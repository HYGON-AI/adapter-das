# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from tools import ci_runtime_deps
from tools.ci_runtime_deps import (absent_requirements, constraint_lines,
                                   runtime_requirements)


ROOT = Path(__file__).resolve().parents[2]


def test_both_packaging_models_carry_the_v1_0_1_json_dependency():
    root = runtime_requirements((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    adapter = runtime_requirements(
        (ROOT / "packaging/hcu-adapter/pyproject.toml").read_text(encoding="utf-8"))
    assert "meteorjson>=3.13.0,<4" in root
    assert root == adapter


def test_only_absent_packages_are_selected_and_names_are_canonicalised():
    installed = {"aiohttp", "orjson", "some-pkg"}
    requirements = ["aiohttp", "Some-Pkg>=2", "orjson ; python_version < '3'",
                    "MeteorJSON>=3.13.0,<4", "missing ; sys_platform == 'plan9'"]
    absent, present = absent_requirements(requirements, installed.__contains__)
    assert absent == ["MeteorJSON>=3.13.0,<4"]
    assert present == ["aiohttp", "Some-Pkg>=2"]


@pytest.mark.parametrize("freeze, expected", [
    ("aiohttp==3.9.0\ntorch==2.13.0\n", ["aiohttp==3.9.0", "torch==2.13.0"]),
    ("-e /__w/adapter-das/adapter-das\nhcu-adapter @ file:///w/hcu_adapter-1.whl\n"
     "# via -r requirements.txt\n\nxgrammar==0.2.8\n", ["xgrammar==0.2.8"]),
    ("  spaced == 1.0  \npip==25.0\n", ["spaced == 1.0", "pip==25.0"]),
])
def test_freeze_becomes_constraints_for_pinned_lines_only(freeze, expected):
    assert constraint_lines(freeze) == expected


def test_nothing_absent_installs_nothing(tmp_path, monkeypatch, capsys):
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project.optional-dependencies]\nsglang-runtime = ["a==1"]\n',
                         encoding="utf-8")
    monkeypatch.setattr(ci_runtime_deps, "installed_distribution", lambda name: True)
    calls = []
    monkeypatch.setattr(ci_runtime_deps, "install", calls.append)
    assert ci_runtime_deps.main(["--pyproject", str(pyproject)]) == 0
    assert calls == []
    assert "1 present, 0 absent" in capsys.readouterr().out


def test_absent_packages_are_installed_and_checked_again(tmp_path, monkeypatch, capsys):
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        '[project.optional-dependencies]\nsglang-runtime = ["a==1", "b>=2", "c<9"]\n',
        encoding="utf-8")
    have = {"a"}
    monkeypatch.setattr(ci_runtime_deps, "installed_distribution", have.__contains__)
    calls = []
    monkeypatch.setattr(ci_runtime_deps, "install",
                        lambda absent: (calls.append(absent), have.update(("b", "c"))))
    assert ci_runtime_deps.main(["--pyproject", str(pyproject)]) == 0
    assert calls == [["b>=2", "c<9"]]


def test_a_package_still_absent_after_install_fails_the_step(tmp_path, monkeypatch, capsys):
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project.optional-dependencies]\nsglang-runtime = ["a==1", "b==2"]\n',
                         encoding="utf-8")
    monkeypatch.setattr(ci_runtime_deps, "installed_distribution", lambda name: name == "a")
    monkeypatch.setattr(ci_runtime_deps, "install", lambda absent: None)
    assert ci_runtime_deps.main(["--pyproject", str(pyproject)]) == 1
    assert "still absent after install: b==2" in capsys.readouterr().err


def test_dry_run_reports_without_installing(tmp_path, monkeypatch, capsys):
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project.optional-dependencies]\nsglang-runtime = ["a==1", "b==2"]\n',
                         encoding="utf-8")
    monkeypatch.setattr(ci_runtime_deps, "installed_distribution", lambda name: name == "a")
    calls = []
    monkeypatch.setattr(ci_runtime_deps, "install", calls.append)
    assert ci_runtime_deps.main(["--pyproject", str(pyproject), "--dry-run"]) == 0
    assert calls == []
    assert "b==2" in capsys.readouterr().out
