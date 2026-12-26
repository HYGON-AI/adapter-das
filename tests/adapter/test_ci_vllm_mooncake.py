# SPDX-License-Identifier: Apache-2.0
"""A successful HTTP request alone cannot qualify Mooncake."""

from copy import deepcopy

import pytest

from tools import vllm_mooncake_probe as probe


@pytest.fixture
def counters():
    fields = (probe.BYTES, probe.TRANSFERS, probe.EXTERNAL, *probe.ERRORS)
    before = {side: dict.fromkeys(fields, 0) for side in ("prefill", "decode")}
    after = deepcopy(before)
    after["prefill"][probe.BYTES] = 1024
    after["prefill"][probe.TRANSFERS] = 1
    after["decode"][probe.EXTERNAL] = 128
    return before, after


def test_external_only():
    samples = """
vllm:prompt_tokens_by_source_total{source="local_cache_hit"} 500
vllm:prompt_tokens_by_source_total{source="external_kv_transfer",engine="0"} 123
vllm:prompt_tokens_by_source_total{source="external_kv_transfer",engine="1"} 1
"""
    assert probe.metrics(samples) == {probe.EXTERNAL: 124}


def test_success(counters):
    assert probe.validate(*counters, "42", "42", "42")["decode"][probe.EXTERNAL] == 128


@pytest.mark.parametrize("field", (probe.EXTERNAL, probe.BYTES, probe.TRANSFERS,
                                   *probe.ERRORS, "missing", "reset", "answer", "both"))
def test_fail_closed(counters, field):
    before, after = counters
    if field in probe.ERRORS:
        after["decode"][field] = 1
    elif field == "missing":
        del before["prefill"][probe.BYTES]
    elif field == "reset":
        before["decode"][probe.EXTERNAL] = 512
    elif field == probe.EXTERNAL:
        after["decode"][field] = 0
    elif field in (probe.BYTES, probe.TRANSFERS):
        after["prefill"][field] = 0
    with pytest.raises(ValueError):
        probe.validate(before, after, "41" if field == "both" else "42",
                       "41" if field in ("answer", "both") else "42", "42")
