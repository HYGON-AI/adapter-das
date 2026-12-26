# SPDX-License-Identifier: Apache-2.0
"""Bind measured projection configurations to the existing IPC model weights."""

import json
from pathlib import Path

import torch

from gemm_repair import lt, native_plans
from projection_tune import SHAPES, launch, pack


class ProjectionPlans:
    def __init__(self):
        self.configs = json.loads(Path("projection_plans.json").read_text())
        self.weights = {}

    def prepare(self, label, weights):
        if label in self.weights:
            return
        config = self.configs[label]
        n, k = SHAPES[label]
        if not weights or any(weight.shape != (n, k) for weight in weights):
            raise ValueError(f"projection {label} weights do not match {(n, k)}")
        if isinstance(config, int):
            w = weights[0]
            q = w.new_empty((8, k))
            r = torch.empty(8, device=w.device, dtype=torch.float32)
            c = torch.empty((n, 1), device=w.device, dtype=torch.float32)
            if config not in native_plans(q, r, w, c):
                raise RuntimeError(f"missing hipBLASLt solution {config} for {label}")
        self.weights[label] = (
            {id(weight): pack(weight, config[0], config[1]) for weight in weights}
            if isinstance(config, list) and config[-1]
            else {}
        )

    def project(self, label, q, r, pair):
        w, c = pair
        config = self.configs[label]
        if isinstance(config, int):
            return lt(q, r, w, c, config)
        n, k = SHAPES[label]
        weight = self.weights[label][id(w)] if config[-1] else w
        return launch(q, r, weight, c, n, k, config)
