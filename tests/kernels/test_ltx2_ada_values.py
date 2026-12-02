"""Audit upstream LTX2 Ada fusion against the unfused model on HCU.

Run in the SGLang container with HCU_ADAPTER_RUN_GPU_TESTS=1:
    python -m pytest tests/kernels/test_ltx2_ada_values.py -q
No replacement kernel or model patch is installed by these tests.
"""

import os
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    os.environ.get("HCU_ADAPTER_RUN_GPU_TESTS") != "1",
    reason="requires HCU_ADAPTER_RUN_GPU_TESTS=1",
)


@pytest.fixture
def ops():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires a HIP device")
    from sglang.kernels.ops.diffusion import ltx2_ada_values9
    from sglang.multimodal_gen.runtime.models.dits import ltx_2

    return ltx2_ada_values9, ltx_2


def _reference(model, table, timestep):
    # Execute the actual pre-fusion model method, including its three slices.
    return tuple(
        output
        for start in (0, 3, 6)
        for output in model.LTX2TransformerBlock.get_ada_values(
            None, table, timestep.shape[0], timestep, slice(start, start + 3)
        )
    )


def _assert_bits(outputs, refs):
    assert len(outputs) == len(refs) == 9
    for output, ref in zip(outputs, refs):
        assert output.shape == ref.shape
        assert output.dtype == ref.dtype == torch.bfloat16
        assert torch.equal(torch.isnan(output), torch.isnan(ref))
        valid = ~torch.isnan(ref)
        # Includes signs of zero and infinities; NaN payloads are unspecified.
        assert torch.equal(output.view(torch.int16)[valid], ref.contiguous().view(torch.int16)[valid])


@pytest.mark.parametrize("shape", [(1, 1, 256), (2, 3, 768), (1, 1, 2048), (1, 1, 4096), (2, 17, 8192)])
@pytest.mark.parametrize("table_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("gapped", [False, True])
def test_shapes_rounding_and_storage(ops, shape, table_dtype, gapped):
    fused, model = ops
    batch, seq, hidden = shape
    generator = torch.Generator(device="cuda").manual_seed(918)
    backing = torch.randn(28, hidden, device="cuda", dtype=table_dtype, generator=generator)
    table = backing[1::3] if gapped else backing[:9].contiguous()
    timestep = torch.randn(batch, seq, 9 * hidden, device="cuda", dtype=torch.bfloat16, generator=generator)
    before = table.clone(), timestep.clone()
    with torch.inference_mode():
        outputs = fused(table, timestep)
        _assert_bits(outputs, _reference(model, table, timestep))
    assert all(t.is_contiguous() for t in outputs)
    assert len({t.untyped_storage().data_ptr() for t in outputs}) == 1
    assert [t.storage_offset() for t in outputs] == [i * batch * seq * hidden for i in range(9)]
    assert outputs[0].untyped_storage().data_ptr() not in (
        table.untyped_storage().data_ptr(), timestep.untyped_storage().data_ptr()
    )
    assert torch.equal(table, before[0]) and torch.equal(timestep, before[1])
    # Consumers may use each independent output without corrupting its peers.
    other = outputs[1].clone()
    with torch.inference_mode():
        outputs[0].fill_(7)
    assert torch.equal(outputs[1], other)


@pytest.mark.parametrize("table_dtype", [torch.bfloat16, torch.float32])
def test_all_bf16_storage_values_and_special_pairs(ops, table_dtype):
    fused, model = ops
    hidden, seq = 256, 256
    bits = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16)
    values = bits.view(torch.bfloat16).reshape(1, seq, hidden)
    timestep = values[:, :, None, :].expand(1, seq, 9, hidden).reshape(1, seq, 9 * hidden).contiguous()
    special = torch.tensor(
        [0., -0., 1., -1., 2**-133, -2**-133, 2**-126, -2**-126,
         1.00390625, 1.00390625 + 2**-20, 1.00390625 - 2**-20,
         3.3895313892515355e38, float("inf"), -float("inf"), float("nan")],
        device="cuda", dtype=table_dtype,
    )
    for offset in (0, 4, 9):
        table = special.repeat((9 * hidden + 14) // 15 + 1)[offset:offset + 9 * hidden].reshape(9, hidden)
        _assert_bits(fused(table, timestep), _reference(model, table, timestep))
    # Cancellation, signed-zero addition, overflow and NaN pairs on every bit.
    table = bits.view(torch.bfloat16).reshape(256, 256)[:9].to(table_dtype)
    timestep = (-table.to(torch.bfloat16)).reshape(1, 1, 9 * hidden).expand(1, seq, -1).contiguous()
    _assert_bits(fused(table, timestep), _reference(model, table, timestep))


def test_fp32_table_is_rounded_before_addition(ops):
    fused, model = ops
    table = torch.full((9, 256), 1.00390625, device="cuda", dtype=torch.float32)
    timestep = torch.full((1, 1, 9 * 256), -1., device="cuda", dtype=torch.bfloat16)
    outputs = fused(table, timestep)
    _assert_bits(outputs, _reference(model, table, timestep))
    # A single final cast would produce 0.00390625 instead of zero.
    wrong = (table + timestep.reshape(9, 256).float()).to(torch.bfloat16)
    assert not torch.equal(outputs[0], wrong[0].reshape(1, 1, 256))


@pytest.mark.parametrize("hidden", [2048, 4096])
def test_graph_replay_changed_inputs(ops, hidden):
    fused, model = ops
    table = torch.randn(18, hidden, device="cuda", dtype=torch.float32)[::2]
    timestep = torch.randn(1, 1, 9 * hidden, device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fused(table, timestep)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = fused(table, timestep)
    addresses = [t.data_ptr() for t in outputs]
    for value in (0., -1., 0.00390625):
        timestep.fill_(value)
        table.add_(0.125)
        graph.replay()
        _assert_bits(outputs, _reference(model, table, timestep))
        assert [t.data_ptr() for t in outputs] == addresses


def test_model_dispatch_and_rejection(ops):
    fused, model = ops
    import sglang.kernels.ops.diffusion as facade

    table = torch.randn(9, 2048, device="cuda", dtype=torch.float32)
    timestep = torch.randn(1, 1, 9 * 2048, device="cuda", dtype=torch.bfloat16)
    with patch.object(model, "get_tp_world_size", return_value=1), patch.object(
        model, "_LTX2_FUSED_ADA_VALUES_RUNTIME_DISABLED", False
    ), patch.object(facade, "ltx2_ada_values9", wraps=fused) as call:
        _assert_bits(model._ltx2_try_fused_ada_values9(table, 1, timestep), _reference(model, table, timestep))
        call.assert_called_once()
        for tab, batch, step in (
            (table, 2, timestep), (table.cpu(), 1, timestep),
            (table.double(), 1, timestep), (table.t().contiguous().t(), 1, timestep),
            (table[:8], 1, timestep), (table[:, :2047], 1, timestep[..., :9 * 2047].contiguous()),
            (table, 1, timestep.float()), (table, 1, timestep.cpu()),
            (table, 1, timestep.expand(2, 1, -1)),
        ):
            assert model._ltx2_try_fused_ada_values9(tab, batch, step) is None
        assert call.call_count == 1
        with patch.object(model, "get_tp_world_size", return_value=2):
            assert model._ltx2_try_fused_ada_values9(table, 1, timestep) is None
        with patch.object(facade, "ltx2_ada_values9", side_effect=RuntimeError("test build failure")):
            assert model._ltx2_try_fused_ada_values9(table, 1, timestep) is None
            assert model._LTX2_FUSED_ADA_VALUES_RUNTIME_DISABLED
            assert model._ltx2_try_fused_ada_values9(table, 1, timestep) is None


def test_compile_fullgraph_changed_inputs(ops):
    fused, model = ops
    table = torch.randn(9, 2048, device="cuda", dtype=torch.float32)
    timestep = torch.randn(1, 1, 9 * 2048, device="cuda", dtype=torch.bfloat16)
    compiled = torch.compile(fused, fullgraph=True)
    for value in (0.25, -0.5):
        timestep.fill_(value)
        table.add_(0.125)
        _assert_bits(compiled(table, timestep), _reference(model, table, timestep))
