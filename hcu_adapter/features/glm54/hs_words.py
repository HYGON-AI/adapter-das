# SPDX-License-Identifier: Apache-2.0
"""BF16 vocabulary projection with a read-only consumer-side tile layout."""
import ctypes as ct
from hcu_vllm_das.parallel.glm54_decode import load_kernel

import torch

_lib = load_kernel("words")
_lib.project.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 4


def pack(w):
    if w.dtype != torch.bfloat16 or w.shape[1] != 6144 or len(w) % 16:
        raise ValueError("Expected BF16 16-row projection tiles")
    return w.view(-1, 16, 192, 2, 4, 4).permute(0, 2, 4, 1, 3, 5).contiguous()


def words(x, weight, *, top):
    m = len(x)
    if (m != (8 if top else 32) or weight.shape != (9680, 192, 4, 16, 2, 4)
            or weight.dtype != torch.bfloat16 or weight.device != x.device):
        raise ValueError("Unexpected packed vocabulary projection layout")
    a = pack(torch.nn.functional.pad(x, (0, 0, 0, 8)) if top else x.contiguous())
    out = x.new_empty((m, 154880), dtype=torch.float32)
    rc = _lib.project(m, 1 if top else 2, 8 if top else 4, a.data_ptr(),
                      weight.data_ptr(), out.data_ptr(), torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"Vocabulary kernel launch failed {rc}")
    return out.argmax(-1) if top else out


class PackedHead(torch.nn.Module):
    """The consumer shares a single packed projection between target and draft."""
    def __init__(self, w):
        super().__init__()
        if w.shape != (154880,6144):
            raise ValueError("Unsupported GLM vocabulary")
        self.weight = torch.nn.Parameter(pack(w), requires_grad=False)
        self.in_features = 6144
        self.out_features = 154880

    def project_words(self, x, *, top=False):
        if x.ndim != 2 or x.size(1) != self.in_features or x.dtype != torch.bfloat16:
            raise ValueError("Invalid vocabulary activations")
        if not len(x):
            return x.new_empty((0,), dtype=torch.long) if top else x.new_empty((0,154880), dtype=torch.float32)
        tile = 8 if top else 32
        out = []
        for part in x.split(tile):
            y = part if len(part) == tile else torch.nn.functional.pad(part, (0,0,0,tile-len(part)))
            out.append(words(y, self.weight, top=top)[:len(part)])
        return out[0] if len(out) == 1 else torch.cat(out)

    def forward(self, x):
        return self.project_words(x).bfloat16()


def bounded_project(x, pair, *, swiglu=False):
    # Only the two draft N=6144 projections use hipBLASLt. Limit creation
    # of late plans to widths already present at full batch.
    from hcu_vllm_das.parallel.glm54_ops import project
    m = len(x)
    if 0 < m < 32 and m != 8 and pair[0].shape[0] == 6144:
        x = torch.nn.functional.pad(x, (0, 0, 0, (8 if m < 8 else 32) - m))
    elif 32 < m < 64 and m != 48 and pair[0].shape[0] == 6144:
        x = torch.nn.functional.pad(x, (0, 0, 0, (48 if m < 48 else 64) - m))
    return project(x, pair, swiglu=swiglu)[:m]
