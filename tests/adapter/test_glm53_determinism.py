# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.3 determinism contracts with CPU tensors and host/kernel substitutes."""

import importlib.util
import sys
from itertools import product
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from hcu_adapter.features.dsa import dsa_topk
from hcu_adapter.infra import registry

_ROOT = Path(__file__).resolve().parents[2]
_FEATURES = "hcu_adapter.features.glm53_determinism"


class _HipTensor(torch.Tensor):
    @property
    def is_cuda(self):
        return True


class _Pointer:
    def __init__(self, data, offsets=0):
        self.data = data
        self.offsets = offsets

    def __add__(self, offset):
        return _Pointer(self.data, self.offsets + offset)

    @classmethod
    def from_tensor(cls, tensor):
        size = tensor.untyped_storage().nbytes() // tensor.element_size()
        flat = tensor.as_strided((size,), (1,), storage_offset=0)
        return cls(flat, tensor.storage_offset())


class _Launch:
    def __init__(self, run):
        self.run = run
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **meta):
            self.calls.append((grid, meta))
            self.run(grid, *args, **meta)

        return launch


@pytest.fixture
def cpu_host(monkeypatch):
    """Load the actual adapter code without importing an accelerator runtime."""
    staged = {}

    def module(name, **attrs):
        if name not in staged:
            value = ModuleType(name)
            value.__path__ = []
            staged[name] = value
            monkeypatch.setitem(sys.modules, name, value)
            parent, _, name_part = name.rpartition(".")
            if parent:
                setattr(module(parent), name_part, value)
        value = staged[name]
        for key, attr in attrs.items():
            setattr(value, key, attr)
        return value

    def load(name):
        path = _ROOT.joinpath(*name.split(".")).with_suffix(".py")
        spec = importlib.util.spec_from_file_location(name, path)
        value = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(value)
        return value

    def write(ptr, value, mask):
        ptr.data[ptr.offsets[mask]] = value[mask].as_subclass(torch.Tensor)

    pid = []
    triton = module("triton", cdiv=lambda n, tile: (n + tile - 1) // tile,
                    jit=lambda fn=None, **kwargs: fn if fn is not None else lambda f: f)
    tl = module("triton.language", constexpr=int, program_id=lambda axis: torch.tensor(pid[axis]),
                int64=torch.int64, float32=torch.float32, bfloat16=torch.bfloat16,
                cdiv=triton.cdiv, static_range=range, arange=torch.arange,
                store=write, zeros=lambda shape, dtype: torch.zeros(shape, dtype=dtype))

    def emulate(fn, pointer_count):
        def run(grid, *args, **meta):
            operands = tuple(_Pointer.from_tensor(tensor) for tensor in args[:pointer_count])
            dimensions = tuple(torch.tensor(value) for value in args[pointer_count:])
            tile = {key: value for key, value in meta.items() if key.isupper()}
            for indices in product(*(range(blocks) for blocks in grid)):
                pid[:] = indices
                fn(*operands, *dimensions, **tile)

        return _Launch(run)

    monkeypatch.setattr(torch.version, "hip", "cpu-contract")
    monkeypatch.setattr(registry, "register", lambda *args, **kwargs: None)
    return SimpleNamespace(module=module, load=load, emulate=emulate, tl=tl)


def test_kpool_bridge_ownership_projections_and_overlap(cpu_host, monkeypatch):
    from contextlib import nullcontext

    from hcu_adapter.features.glm53_determinism import (
        kpool_indexer,
        kpool_topk,
    )
    from hcu_adapter.infra import glm53_launch

    class Linear:
        def apply(self, layer, x, bias=None):
            return "original"

    class Quantized(Linear):
        pass

    class Layer:
        def __init__(self, method, dtype):
            self.quant_method = method
            self.weight = torch.ones(4, 16, dtype=dtype)

        def __call__(self, x):
            return self.quant_method.apply(self, x), None

    class Indexer:
        index_topk, index_kpool, n_heads, softmax_scale = 2048, 4, 4, 0.125

        def __init__(self):
            self.wq_b = Layer(Quantized(), torch.bfloat16)
            self.wk = Layer(Linear(), torch.bfloat16)
            self.weights_proj = Layer(Linear(), torch.float32)
            self.index_kpool_compress_gate = self.wk.weight
            self.compress_gate_stream = SimpleNamespace(wait_stream=lambda s: None)

        def _get_q_k_bf16(self, q, x, pos, dual, batch, *, precompute_compress_gate,
                          precompute_head_gate):
            assert not precompute_compress_gate
            weights = self._project_and_scale_head_gates(x) if precompute_head_gate else None
            return q, self.wk(x)[0], None, weights

        def _compress_write(self, *args, gate_score, **kwargs):
            return gate_score

        def _full_topk_for_short_sequence(self, metadata, device):
            return "original"

    cpu_host.module("sglang.srt.layers.quantization.unquant", UnquantizedLinearMethod=Linear)
    module = cpu_host.module("sglang.srt.layers.attention.dsa.dsa_indexer_kpool",
                             IndexerKPool=Indexer, rotate_activation=lambda x: "original")
    target = cpu_host.module("sglang.kernels.ops.attention.dsa.kpool_topk_transform",
                             fast_kpool_topk_transform_fused=None)
    pool = cpu_host.module("sglang.srt.layers.attention.dsa.kpool_fp8_index",
                           _kpool_topk_v2_enabled=lambda: True)
    fused = SimpleNamespace(get=lambda: False)
    cpu_host.module("sglang.srt.environ", envs=SimpleNamespace(SGLANG_DSA_FUSE_TOPK=fused))
    monkeypatch.setattr(dsa_topk, "_ordered", False)
    monkeypatch.setattr(glm53_launch, "_hcu_entry_point", lambda: True)
    monkeypatch.setattr(glm53_launch, "importlib", SimpleNamespace(
        util=SimpleNamespace(find_spec=lambda name: object())))
    monkeypatch.delenv("SGLANG_PLUGINS", raising=False)
    dsa_topk.install_ordered_short_kpool()
    for plugins in ("", "x,hcu"):
        monkeypatch.setenv("SGLANG_PLUGINS", plugins)
        dsa_topk.install_ordered_short_kpool()
        assert pool._kpool_topk_v2_enabled()
        assert not dsa_topk._ordered and target.fast_kpool_topk_transform_fused is None
    monkeypatch.setenv("SGLANG_PLUGINS", "none")
    bindings = []
    monkeypatch.setattr(registry, "register", lambda name, impl, **kw: bindings.append(name))
    dsa_topk.install_ordered_short_kpool()
    init = Indexer.__init__
    dsa_topk.install_ordered_short_kpool()
    assert Indexer.__init__ is init and dsa_topk._ordered
    assert not pool._kpool_topk_v2_enabled()
    assert bindings == ["dsa_short_topk", "dsa_kpool_topk"]
    assert target.fast_kpool_topk_transform_fused is kpool_topk.fast_kpool_topk_transform_fused
    obj = Indexer()
    meta = SimpleNamespace(get_seqlens_expanded=lambda: torch.tensor([0, 2048]))
    short = obj._full_topk_for_short_sequence(meta, "cpu")
    assert short.shape == (2, 2051) and (short[0] == -1).all()
    assert short[1].tolist() == list(range(2048)) + [-1]*3
    fused.get = lambda: True
    assert obj._full_topk_for_short_sequence(meta, "cpu") == "original"

    calls = []

    def linear(x, w):
        calls.append(x.dtype)
        return (x.float() @ w.float().T).to(x.dtype)

    monkeypatch.setattr(kpool_indexer, "_linear", linear)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    x = torch.ones((2, 16), dtype=torch.bfloat16).as_subclass(_HipTensor)
    assert obj.wq_b(x)[0] == "original"  # retain quantized dispatch
    assert obj.wk.quant_method.apply(obj.wk, x, 3) == "original"
    assert obj.wk(x.float())[0] == "original"
    assert calls == []
    for dual in (False, True):
        calls.clear()
        _, k, score, heads = obj._get_q_k_bf16(None, x, None, dual, None, dual, dual)
        compressed = obj._compress_write(x, k, None, None, 0, meta, gate_score=score)
        weights = obj._resolve_head_gate_weights(x, torch.ones(2, 4, 1), heads)
        assert torch.equal(compressed, k) and (weights == 1).all()
        assert calls.count(torch.bfloat16) == 2 and calls.count(torch.float32) == 1
    assert module.rotate_activation(torch.ones(8)) == "original"
    q = (torch.arange(128) % 5).bfloat16()
    assert torch.equal(module.rotate_activation(q), kpool_indexer.butterfly128(q))


def test_kpool_hadamard_and_optional_writer(monkeypatch):
    from hcu_adapter.features.dsa import kpool_write_emu as writer
    from hcu_adapter.features.glm53_determinism.kpool_indexer import butterfly128

    x = (torch.arange(8 * 4 * 128) % 43 - 21).view(8, 4, 128).bfloat16()
    y = butterfly128(x)
    assert torch.equal(y[5], butterfly128(x[5]))
    torch.testing.assert_close(y.float(), (x.float() @ writer._hadamard128()).bfloat16().float())
    monkeypatch.setattr(dsa_topk, "_ordered", True)
    monkeypatch.setattr(writer, "_H128", None)
    for rounding in (False, True):
        ape = torch.zeros(4, 128)
        packed, sf = writer._softmax_rotate_quant(x, -x, ape, rounding)
        single, scale = writer._softmax_rotate_quant(x[5:6], -x[5:6], ape, rounding)
        assert torch.equal(single.view(torch.uint8), packed[5:6].view(torch.uint8))
        assert torch.equal(scale, sf[5:6]) and writer._H128 is None


def test_ordered_kpool_jit_cache(cpu_host, tmp_path):
    module = cpu_host.load(f"{_FEATURES}.kpool_topk")
    calls = []
    cpu_host.module("sglang.kernels.jit.utils", load_jit=lambda name, **kw: calls.append((name, kw)))
    cpu_host.module("sglang.kernels.jit.utils.compile.cache", cache_root=lambda: tmp_path)
    for k in (160, 512, 160):
        module._jit(k)
    assert len(calls) == 2 and calls[0][0] != calls[1][0]
    for k, (_, spec) in zip((160, 512), calls):
        path = Path(spec["cuda_files"][0])
        assert path.parent == tmp_path / "hcu_adapter" and path.read_text() == module._SOURCE
        assert spec["cuda_wrappers"] == [("transform", "ordered_kpool::transform")]
        assert spec["extra_cuda_cflags"] == [f"-DADAPTER_GROUP_TOPK={k}"]


def test_kpool_mqa_gather_and_paged_share_scores(cpu_host, monkeypatch):

    class Bits(torch.Tensor):
        def to(self, dtype, *, bitcast=False):
            return self.view(dtype) if bitcast else super().to(dtype)

    def read(ptr, mask=None, other=0):
        if mask is None:
            out = ptr.data[ptr.offsets]
        else:
            pos = torch.where(mask, ptr.offsets, 0)
            out = torch.where(mask, ptr.data[pos], other)
        return out.as_subclass(Bits)

    tl = cpu_host.tl
    tl.int32, tl.load, tl.where = torch.int32, read, torch.where
    tl.full = lambda shape, value, dtype: torch.full(shape, value, dtype=dtype)
    tl.maximum = lambda x, y: torch.clamp_min(x, y)
    tl.sum = lambda x, axis: x.sum(dim=axis)
    mqa = cpu_host.load("hcu_adapter.features.dsa.mqa_logits_triton")
    paged = mqa._paged_mqa_logits_kernel = cpu_host.emulate(mqa._paged_mqa_logits_kernel, 7)
    ragged = mqa._ragged_mqa_logits_kernel = cpu_host.emulate(mqa._ragged_mqa_logits_kernel, 7)
    monkeypatch.setenv("HCU_DSA_PRESHUFFLE", "1")
    monkeypatch.setattr(dsa_topk, "_ordered", True)
    # Two queries, a partially filled final page and reversed physical page IDs.
    n, h, dim, count = 2, 4, 128, 649
    q = ((torch.arange(n*h*dim).reshape(n, h, dim) % 19 - 9) / 8).to(torch.float8_e4m3fn)
    k = ((torch.arange(11*64*dim).reshape(-1, dim) % 23 - 11) / 4).to(torch.float8_e4m3fn)
    scale = torch.linspace(0.25, 1.5, len(k))
    weights = torch.arange(n*h).reshape(n, h).float() - 3
    pages = torch.empty((11, 64*132), dtype=torch.uint8)
    pages[:, :64*128] = k.view(torch.uint8).reshape(11, 4, 16, 8, 16).transpose(2, 3).reshape(11, -1)
    pages[:, 64*128:].view(torch.float32).copy_(scale.reshape(11, 64))
    table = torch.arange(10, -1, -1, dtype=torch.int32).expand(n, -1)
    lengths = torch.tensor([320, count], dtype=torch.int32)
    result = mqa.triton_paged_mqa_logits(q, pages.flip(0).view(11, 64, 1, 132), weights,
                                         lengths, table, max_context_len=720)
    routed = mqa.triton_paged_ps1_mqa_logits(
        q, pages.flip(0).view(11, 64, 1, 132), weights, lengths, table, 720,
        preshuffle=True, kv_block_size=64,
    )
    assert torch.equal(routed, result)
    assert paged.calls[0][1]["PRESHUFFLE"]
    for size in (1, 2, 4, 8):
        small = torch.empty((1, size * 132), dtype=torch.uint8)
        small[:, :size * 128] = k[:size].view(torch.uint8).reshape(1, -1)
        small[:, size * 128:].view(torch.float32).copy_(scale[:size])
        small_result = mqa.triton_paged_mqa_logits(
            q, small.view(1, size, 1, 132), weights, lengths.clamp_max(size), table[:, -1:]
        )
        assert not paged.calls[-1][1]["PRESHUFFLE"]
        assert torch.equal(small_result, result[:, :size])
    starts = torch.tensor([0, 327], dtype=torch.int32)
    gathered = torch.cat([k[:327], k[:count]])
    sf = torch.cat([scale[:327], scale[:count]])
    scores = mqa.triton_ragged_mqa_logits(q, gathered, sf, weights, starts, starts+lengths, clean_logits=True)
    assert paged.calls[0][1]["SLOT_TILE"] == ragged.calls[0][1]["TT"] == 64
    assert paged.calls[0][1]["num_warps"] == ragged.calls[0][1]["num_warps"] == 4
    for row, (start, length) in enumerate(zip(starts, lengths)):
        src = gathered[start:start+length].float()
        expected = ((src @ q[row].float().T).relu() @ weights[row]) * sf[start:start+length]
        assert torch.equal(result[row, :length], expected)
        assert torch.equal(scores[row, start:start+length], expected)
        assert (result[row, length:] == 0).all()
        assert scores[row, :start].isneginf().all() and scores[row, start+length:].isneginf().all()
    monkeypatch.setattr(dsa_topk, "_ordered", False)
    mqa.triton_ragged_mqa_logits(q, k[:count], scale[:count], weights, starts, starts+lengths, clean_logits=True)
    assert ragged.calls[-1][1]["TT"] == 256
