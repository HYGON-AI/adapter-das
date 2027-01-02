# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""L1 device coverage of AITER paged MQA and the native Triton fallback."""

import pytest
import torch

from tools.check_vllm_paged_mqa_aiter import CASES, check_case


@pytest.mark.parametrize("heads,page_stride", CASES)
def test_paged_mqa_graph_replay(monkeypatch, heads, page_stride):
    if not (torch.cuda.is_available() and torch.version.hip):
        pytest.skip("requires HCU")
    from vllm.v1.worker import workspace

    monkeypatch.setattr(workspace, "_manager", workspace.WorkspaceManager(torch.device("cuda")))
    check_case(heads, page_stride)
