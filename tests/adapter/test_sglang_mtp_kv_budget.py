# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Private MTP KV sizing on SGLang 1.0.x (upstream #59892)."""

import sys
from types import SimpleNamespace as NS

import pytest

from hcu_adapter.bridges import sglang_spec_kv as bridge
from hcu_adapter.infra import registry


@pytest.fixture
def host(monkeypatch):
    monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)
    monkeypatch.setitem(sys.modules, "sglang.version", NS(__version__="1.0.0+test"))
    spec = NS(speculative_draft_model_path=None)
    module = NS(
        get_spec=lambda: spec,
        SpecAuxHiddenStateConfig=NS(
            eagle_draft_num_layers=None, draft_kv_num_layers=None
        ),
    )

    def native(*, config, server_args, model_config, spec_algorithm, is_draft_worker):
        config.calls += 1
        if is_draft_worker or not (spec_algorithm.is_eagle() or spec_algorithm.is_standalone()):
            return
        draft = server_args.draft
        config.draft_model_config = draft
        config.draft_kv_num_layers = draft.num_nextn_predict_layers
        chosen = draft if spec.speculative_draft_model_path else model_config
        config.eagle_draft_num_layers = chosen.num_nextn_predict_layers

    module._resolve_eagle_aux_hidden_state = native
    return module


def _run(
    host, *, target=None, depth=1, alg="EAGLE", worker=False, swa=(), compressed=False
):
    config = NS(
        calls=0,
        eagle_draft_num_layers=None,
        eagle_draft_swa_num_layers=None,
        draft_kv_num_layers=None,
        draft_model_config=None,
    )
    draft = NS(
        num_nextn_predict_layers=depth,
        is_hybrid_swa=bool(swa),
        swa_attention_layer_ids=swa,
        is_compressed_kv_arch=compressed,
    )
    host._resolve_eagle_aux_hidden_state(
        config=config,
        server_args=NS(draft=draft),
        model_config=NS(num_nextn_predict_layers=target),
        spec_algorithm=NS(
            is_eagle=lambda: alg in ("EAGLE", "EAGLE3"),
            is_eagle3=lambda: alg == "EAGLE3",
            is_standalone=lambda: alg == "STANDALONE",
        ),
        is_draft_worker=worker,
    )
    assert config.calls == 1
    return config


def test_bundled_mtp_matches_explicit_draft(host):
    bridge._install_mtp_kv_budget(host)
    wrapped = host._resolve_eagle_aux_hidden_state
    bridge._install_mtp_kv_budget(host)
    assert host._resolve_eagle_aux_hidden_state is wrapped
    bundled = _run(host)
    host.get_spec().speculative_draft_model_path = "/same/checkpoint"
    explicit = _run(host)
    assert bundled.eagle_draft_num_layers == explicit.eagle_draft_num_layers == 1
    assert bundled.draft_kv_num_layers == 1


def test_bundled_mtp_on_v101(host, monkeypatch):
    # v1.0.1 sizes a path-less pool off the target config exactly as v1.0.0 does.
    monkeypatch.setattr(sys.modules["sglang.version"], "__version__", "1.0.1")
    bridge._install_mtp_kv_budget(host)
    result = _run(host, swa=(0, 2))
    assert result.eagle_draft_num_layers == 1
    assert result.eagle_draft_swa_num_layers == 2


@pytest.mark.parametrize("compressed, expected", [(False, 2), (True, None)])
def test_bundled_mtp_uses_draft_swa_layout(host, compressed, expected):
    bridge._install_mtp_kv_budget(host)
    result = _run(host, depth=3, swa=(0, 2), compressed=compressed)
    assert result.eagle_draft_num_layers == 3
    assert result.eagle_draft_swa_num_layers == expected


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({"target": 0}, 0),
        ({"target": 2}, 2),
        ({"depth": None}, None),
        ({"alg": "EAGLE3"}, None),
        ({"alg": "STANDALONE"}, None),
        ({"alg": "NONE"}, None),
        ({"worker": True}, None),
    ],
)
def test_preserve_native_resolution(host, kwargs, expected):
    bridge._install_mtp_kv_budget(host)
    result = _run(host, **kwargs)
    assert result.eagle_draft_num_layers == expected
    assert result.eagle_draft_swa_num_layers is None


def test_keep_native_backport(host):
    native = host._resolve_eagle_aux_hidden_state

    def fixed(**kwargs):
        native(**kwargs)
        kwargs["config"].eagle_draft_num_layers = 4

    host._resolve_eagle_aux_hidden_state = fixed
    bridge._install_mtp_kv_budget(host)
    assert _run(host).eagle_draft_num_layers == 4


def test_skip_disabled_and_other_versions(host, monkeypatch):
    original = host._resolve_eagle_aux_hidden_state
    monkeypatch.setenv("HCU_DISABLE_OPS", "mtp_kv_budget")
    bridge._install_mtp_kv_budget(host)
    assert host._resolve_eagle_aux_hidden_state is original
    monkeypatch.delenv("HCU_DISABLE_OPS")
    monkeypatch.setattr(sys.modules["sglang.version"], "__version__", "1.1.0")
    bridge._install_mtp_kv_budget(host)
    assert host._resolve_eagle_aux_hidden_state is original


def test_registration_precedes_publication(host, monkeypatch):
    original = host._resolve_eagle_aux_hidden_state

    def reject(*args, **kwargs):
        raise ValueError("registration refused")

    monkeypatch.setattr(registry, "register", reject)
    with pytest.raises(ValueError, match="registration refused"):
        bridge._install_mtp_kv_budget(host)
    assert host._resolve_eagle_aux_hidden_state is original
