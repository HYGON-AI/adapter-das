# SPDX-License-Identifier: Apache-2.0
"""HCU GEMM selection must survive spawn via config, without changing upstream defaults."""
import argparse
import json
from types import SimpleNamespace as NS

import pytest

from hcu_adapter.bridges import vllm_cli, vllm_gemm


@pytest.fixture
def parser(monkeypatch):
    monkeypatch.setattr(vllm_cli, "_switches", {})
    p = argparse.ArgumentParser()
    p.add_argument("--linear-backend", default="auto", choices=["auto", "torch"])
    p.add_argument("--additional-config", type=json.loads, default={})
    vllm_cli.add_config_switches(p)
    vllm_cli.add_config_switches(p)
    return p


@pytest.mark.parametrize("flag", ["--linear-backend", "--gemm-backend"])
@pytest.mark.parametrize("first", [False, True])
def test_boltops_cli_preserves_config_and_defaults(parser, flag, first):
    opt = [flag, "boltops"]
    other = ["--additional-config", '{"other": 3}']
    args = parser.parse_args(opt + other if first else other + opt)
    assert vars(args) == dict(linear_backend="auto",
                              additional_config={"other": 3, "hcu_gemm_backend": "boltops"})
    assert vllm_gemm.selected(args)
    assert not vllm_gemm.selected(parser.parse_args([]))
    assert parser.parse_args(["--gemm-backend", "auto"]).additional_config == {}
    assert parser.parse_args(["--linear-backend", "torch"]).linear_backend == "torch"


@pytest.mark.parametrize("args", [
    ["--gemm-backend", "unknown"],
    ["--gemm-backend", "boltops", "--linear-backend", "torch"],
    ["--linear-backend", "boltops", "--gemm-backend", "auto"],
    ["--linear-backend", "boltops", "--additional-config", '{"hcu_gemm_backend":"auto"}'],
])
def test_conflicting_backends_fail_before_loading(parser, args):
    with pytest.raises(SystemExit):
        parser.parse_args(args)


def test_invalid_and_disabled(monkeypatch):
    vllm_gemm.validate(NS(additional_config={}))
    with pytest.raises(ValueError, match="Unknown"):
        vllm_gemm.validate(NS(additional_config={"hcu_gemm_backend": "typo"}))
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    with pytest.raises(ValueError, match="VLLM_HCU_USE_CUSTOM_OPS"):
        vllm_gemm.validate(NS(additional_config={"hcu_gemm_backend": "boltops"}))
