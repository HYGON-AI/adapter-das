# SPDX-License-Identifier: Apache-2.0
"""Single-owner choices for the existing 08 placement, fit on Decode steps 82-84."""
LAYOUT = '03d51718b8bd989f237efda4809db3b4ad1ae6b51cd5e5a05850b2fe71472495'
# Bits in increasing order of replicated logical expert IDs.
LAST = (
    8, 0, 130, 66, 3, 167, 2, 35, 193, 221, 36, 142, 87, 4, 2,
    8, 0, 35, 2, 1, 16, 0, 0, 37, 130, 48, 67, 49, 16, 0,
    128, 68, 133, 234, 16, 116, 18, 107, 199, 0, 47, 40, 118, 133, 16,
    205, 58, 100, 0, 202, 72, 96, 1, 1, 163, 5, 4, 16, 0, 36,
    25, 2, 184, 0, 2, 35, 72, 136, 2, 2, 0, 1, 144, 88, 20,
)

def owners(layout):
    from hcu_vllm_das.parallel.glm54_placement import digest
    if digest(layout) != LAYOUT:
        return None
    result = []
    for row, mask in zip(layout, LAST, strict=True):
        slots = [row.index(i) for i in range(256)]
        repeated = [i for i in range(256) if row.count(i) == 2]
        for j, expert in enumerate(repeated):
            if mask & (1 << j):
                slots[expert] = len(row) - 1 - row[::-1].index(expert)
        result.append(slots)
    return result


def install(runner):
    from .preload import static_layout
    plan = owners(static_layout())
    if plan is None:
        return
    for layer, slots in zip(runner.layers[3:], plan, strict=True):
        # Replace only the local routing lookup. Never mutate IPC tensor storage.
        layer["physical"] = layer["physical"].new_tensor(slots)
    print(f"GLM54 static rank={runner.rank} owners={sum(v.bit_count() for v in LAST)}", flush=True)
