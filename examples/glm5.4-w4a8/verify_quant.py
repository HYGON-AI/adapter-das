# SPDX-License-Identifier: Apache-2.0
"""Check projection arithmetic against CPU references using actual layer 3 weights."""
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from hcu_adapter.features.glm54.model import w8
from hcu_adapter.kernels.w4a8_int8_native_triton import w4a8_int8_native_masked_experts


def read(name):
    key = "model.language_model.layers.3." + name
    with safe_open(root / weights[key], framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def project(x, words, scales):
    # Independent signed int4 reconstruction. Products and sums fit exactly
    # in FP32 for this projection (6144 * 128 * 8 < 2**24).
    nibble = torch.arange(8, dtype=torch.int32) * 4
    signed = ((words.unsqueeze(-1) >> nibble) & 15).flatten(1) - 8
    step = (x.float().abs().amax(1, keepdim=True) / 127.5).bfloat16()
    step[step == 0] = torch.finfo(x.dtype).eps
    codes = (x / step).float().round().clamp(-128, 127)
    return ((codes @ signed.float().T) * step.float() * scales.float().T).bfloat16()


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.manual_seed(54)
    root = Path(os.environ['MODEL'])
    weights = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    x = torch.randn(4, 6144).bfloat16()
    x[0].zero_()
    qa = tuple(read("self_attn.q_a_proj." + k) for k in ("weight", "weight_scale"))
    actual = w8(x.cuda(), tuple(v.cuda() for v in qa)).cpu()
    step = (x.float().abs().amax(1, keepdim=True) / 127).clamp_min(1e-12)
    codes = (x.float() / step).round().clamp(-127, 127)
    expected = ((codes.double() @ qa[0].double().T).float() * step * qa[1].T).bfloat16()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    print("PASS W8A8 q_a_proj", list(actual.shape))
    gate, up, down = [
        tuple(read("mlp.experts.0." + proj + "_proj." + k) for k in ("weight_packed", "weight_scale"))
        for proj in ("gate", "up", "down")
    ]
    ref = (torch.nn.functional.silu(project(x, *gate).float()) * project(x, *up).float()).bfloat16()
    expected = project(ref, *down)
    gu = torch.cat([gate[0], up[0]]).view(torch.uint8)
    y = w4a8_int8_native_masked_experts(
        x.cuda()[None], gu.cuda()[None], down[0].view(torch.uint8).cuda()[None],
        torch.cat((gate[1], up[1])).cuda()[None], down[1].cuda()[None],
        torch.tensor([len(x)], device="cuda", dtype=torch.int32)
    )[0].cpu()
    print("W4A8 expert 0", list(y.shape), "max_abs", (y-expected).abs().max().item(),
          "different_elements", int((y!=expected).sum()))
    torch.testing.assert_close(y, expected, atol=0, rtol=0)
    print("PASS W4A8 expert 0")
