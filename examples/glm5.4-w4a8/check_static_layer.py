# SPDX-License-Identifier: Apache-2.0
"""Compare rank 0's first, middle and last static experts with the CT kernel."""
import os
from contextlib import ExitStack
from pathlib import Path

import torch


def local_routes(layout, device):
    from hcu_vllm_das.parallel.glm54_placement import validate

    if layout is None:
        raise ValueError("select a static layout with GLM54_STATIC_MAP or GLM54_C4=1")
    slots = validate(layout)
    row = layout[0][:slots]
    # Eight distinct local routes per token. Only the first contributes.
    ids = (torch.arange(slots, device=device)[:, None] + torch.arange(8, device=device)) % slots
    weights = torch.zeros((slots, 8), device=device)
    weights[:, 0] = 1
    return row, ids, weights, [8] * slots


def main():
    from hcu_adapter.features.glm54 import model
    from hcu_vllm_das.parallel.glm54_hipc import ct_quant, run_received
    from hcu_vllm_das.parallel.glm54_ops import experts

    torch.manual_seed(54)
    row, ids, weights, counts = local_routes(model.static_layout(), "cuda")
    with ExitStack() as stack:
        reader = model.Reader(Path(os.environ["MODEL"]), stack, 0)
        key = "model.language_model.layers.3.mlp.experts"
        packed = reader.experts(key, 3)
        if any(len(t) != len(row) for t in packed):
            raise ValueError("static weight count does not match the rank-local layout")
        x = torch.randn(len(row), 6144, device="cuda").bfloat16()
        q, s = ct_quant(x)
        y = run_received((q[0], s[0]), ids, weights, counts, packed)
        assert torch.isfinite(y).all()
        for slot in (0, len(row) // 2, len(row) - 1):
            prefix = f"{key}.{row[slot]}."

            def weight(proj):
                return (reader.cpu(prefix + proj + ".weight_packed").view(torch.uint8),
                        reader.cpu(prefix + proj + ".weight_scale"))

            a, sa = weight("gate_proj")
            b, sb = weight("up_proj")
            d, sd = weight("down_proj")
            # The independent original CT operator always expects 256 / 8 slots.
            ct = tuple(t.cuda()[None].expand(model.LOCAL, -1, -1).contiguous()
                       for t in (torch.cat((a, b)), d, torch.cat((sa, sb)), sd))
            ref = experts(x[slot:slot+1], torch.arange(8, device="cuda")[None], weights[:1], ct, 0)
            assert torch.equal(y[slot], ref[0].bfloat16()), (slot, row[slot])
            print("matched", slot, row[slot])
        print("REAL PASS", len(row))


if __name__ == "__main__":
    main()
