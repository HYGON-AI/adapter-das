# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import os

import pytest
import torch

from hcu_adapter import diffusion_residual_gate as bridge

pytestmark = pytest.mark.skipif(
    os.environ.get('HCU_ADAPTER_RUN_GPU_TESTS') != '1',
    reason='requires HCU_ADAPTER_RUN_GPU_TESTS=1',
)


def upstream():
    from sglang.kernels.kda_kernels import residual_gate_add_jit as op
    assert torch.version.hip is not None and torch.cuda.is_available()
    assert bridge._INSTALLED
    return op


def exact(out, ref):
    nan = torch.isnan(ref)
    assert torch.equal(torch.isnan(out), nan)
    assert torch.equal(out.view(torch.int16)[~nan], ref.view(torch.int16)[~nan])


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
def test_public_dispatch_broadcasts_tails_and_unaligned(dtype):
    op = upstream()
    torch.manual_seed(42)
    for shape in ((1,17,64), (1,251,2048), (1,15810,4096), (2,33,128), (1,19,63)):
        r = torch.randn(shape, device='cuda', dtype=dtype)
        u = torch.randn_like(r)
        b, t, d = shape
        gates = [torch.randn(gs, device='cuda', dtype=dtype) for gs in
                 ((1,1,d), shape, (b,t,1))]
        if b > 1:
            gates.append(torch.randn(b,9,d,device='cuda',dtype=dtype)[:,2:3,:])
        for gate in gates:
            assert op.can_use_residual_gate_add_cuda(r,u,gate)
            before = tuple(v.clone() for v in (r,u,gate))
            out = op.residual_gate_add(r,u,gate)
            exact(out,r+u*gate)
            assert out.stride() == r.stride()
            assert all(out.data_ptr() != v.data_ptr() for v in (r,u,gate))
            assert all(torch.equal(v, saved) for v, saved in zip((r,u,gate),before))
    r = torch.randn(1089,device='cuda',dtype=dtype)[1:].reshape(1,17,64)
    u = torch.randn_like(r)
    gate = torch.randn(65,device='cuda',dtype=dtype)[1:].reshape(1,1,64)
    assert op.can_use_residual_gate_add_cuda(r,u,gate)
    exact(op.residual_gate_add(r,u,gate),r+u*gate)


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
def test_all_storage_patterns(dtype):
    op = upstream()
    u = torch.arange(65536,device='cuda',dtype=torch.int32).to(torch.int16).view(dtype).reshape(1,1024,64)
    values = torch.tensor([0.,-0.,1.,-1.,.5,-1.0078125,2**-24,2**-126,
                           2**-133,65504.,float('inf'),-float('inf'),float('nan')],
                          device='cuda',dtype=dtype)
    for offset in (0,3,7):
        gate = values.repeat(6)[offset:offset+64].reshape(1,1,64).contiguous()
        r = gate.roll(3,-1).expand_as(u).contiguous()
        exact(op.residual_gate_add(r,u,gate),r+u*gate)


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
def test_public_graph_replay_and_compile(dtype):
    op = upstream()
    r = torch.randn(1,251,2048,device='cuda',dtype=dtype)
    u = torch.randn_like(r)
    gate = torch.randn(1,1,2048,device='cuda',dtype=dtype)
    op.residual_gate_add(r,u,gate)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op.residual_gate_add(r,u,gate)
    for value in (.25,-1.):
        u.fill_(value)
        gate.add_(.125)
        graph.replay()
        exact(out,r+u*gate)
    compiled = torch.compile(op.residual_gate_add, fullgraph=True)
    reference = torch.compile(lambda r,u,g: r+u*g, fullgraph=True)
    exact(compiled(r,u,gate),reference(r,u,gate))


def test_transposed_and_invalid_inputs_keep_torch_and_install_is_idempotent():
    op = upstream()
    factory = op._jit_residual_gate_add_module
    predicate = op.can_use_residual_gate_add_cuda
    bridge.install()
    assert factory is op._jit_residual_gate_add_module
    assert predicate is op.can_use_residual_gate_add_cuda
    r = torch.randn(1,64,17,device='cuda',dtype=torch.bfloat16).transpose(1,2)
    u = torch.randn(r.shape,device='cuda',dtype=r.dtype)
    gate = torch.randn(1,1,64,device='cuda',dtype=r.dtype)
    assert not op.can_use_residual_gate_add_cuda(r,u,gate)
    exact(op.residual_gate_add(r,u,gate),r+u*gate)
    assert not op.can_use_residual_gate_add_cuda(r.float(),u.float(),gate.float())
    assert not op.can_use_residual_gate_add_cuda(r.cpu(),u.cpu(),gate.cpu())
