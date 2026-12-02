import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from hcu_adapter import diffusion_modulate as M


@unittest.skipIf(torch is None, "requires Torch")
class ModulateFallbackTests(unittest.TestCase):
    def test_modulation_arch_allowlist(self):
        arches = ("gfx936:sramecc+:xnack-", "gfx938:sramecc+:xnack-", "gfx942")
        M._supports_modulation_arch.cache_clear()
        self.addCleanup(M._supports_modulation_arch.cache_clear)
        with patch.object(torch.version, "hip", "7.2"), patch.object(
            torch.cuda, "get_device_properties",
            side_effect=lambda device: SimpleNamespace(gcnArchName=arches[device.index]),
        ):
            for index, expected in enumerate((True, True, False)):
                self.assertEqual(M._supports_modulation_arch(torch.device("cuda", index)), expected)

    def test_cpu_inputs_use_current_original(self):
        x = torch.ones(1, 17, 64, dtype=torch.bfloat16)
        row = torch.ones(1, 64, dtype=x.dtype)
        original = Mock(return_value=object())
        with patch.object(M, "_supports_modulation_arch", side_effect=AssertionError("device probe")):
            self.assertIs(M.around_modulate(original, x, row, row), original.return_value)
            self.assertIs(M.around_can_use(original, x, row, row), original.return_value)
        self.assertEqual(original.call_count, 2)

    def test_compile_keeps_original_path(self):
        x = torch.ones(1, 17, 64, dtype=torch.bfloat16)
        row = torch.ones(1, 64, dtype=x.dtype)
        with patch.object(torch.compiler, "is_compiling", return_value=True):
            self.assertFalse(M._supported(x, row, row))


@unittest.skipUnless(
    torch is not None and os.environ.get("HCU_ADAPTER_RUN_GPU_TESTS") == "1",
    "requires HCU_ADAPTER_RUN_GPU_TESTS=1",
)
class ModulateGpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or not M._supports_modulation_arch(torch.device("cuda", 0)):
            raise unittest.SkipTest("requires HIP gfx936 or gfx938")

    def test_random_batched_and_tail_shapes_are_bitexact(self):
        from sgl_kernel.modulate_scale_shift_triton import modulate_scale_shift

        torch.manual_seed(42)
        for dtype in (torch.bfloat16, torch.float16):
            for shape in ((1, 17, 64), (2, 33, 128), (1, 251, 2048), (1, 15810, 4096)):
                with self.subTest(dtype=dtype, shape=shape), torch.inference_mode():
                    x = torch.randn(shape, device="cuda", dtype=dtype)
                    scale = torch.randn(shape[0], shape[2], device="cuda", dtype=dtype)
                    shift = torch.randn_like(scale)
                    inputs = tuple(t.clone() for t in (x, scale, shift))
                    out = modulate_scale_shift(x, scale, shift)
                    ref = x * (1 + scale[:, None]) + shift[:, None]
                    self.assertTrue(torch.equal(out, ref))
                    self.assertNotEqual(out.data_ptr(), x.data_ptr())
                    for t, before in zip((x, scale, shift), inputs):
                        self.assertTrue(torch.equal(t, before))

    def test_special_values_and_storage_rounding(self):
        from sgl_kernel.modulate_scale_shift_triton import modulate_scale_shift

        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype), torch.inference_mode():
                bits = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16)
                x = bits.view(dtype).reshape(1, 1024, 64)
                values = torch.tensor(
                    [0., -0., 1., -1., -0.5, -1.0078125, 0.00390625, 2**-24,
                     2**-126, 2**-133, 65504., float("inf"), -float("inf"), float("nan")],
                    device="cuda", dtype=dtype,
                )
                for offset in (0, 3, 7):
                    scale = values.repeat(6)[offset:offset+64].reshape(1, 64).contiguous()
                    shift = scale.roll(3, 1)
                    out = modulate_scale_shift(x, scale, shift)
                    ref = x * (1 + scale[:, None]) + shift[:, None]
                    finite = ~torch.isnan(ref)
                    self.assertTrue(torch.equal(torch.isnan(out), torch.isnan(ref)))
                    self.assertTrue(torch.equal(out.view(torch.int16)[finite], ref.view(torch.int16)[finite]))

    def test_unsupported_layout_dtype_device_and_alignment(self):
        x = torch.ones(1, 17, 64, device="cuda", dtype=torch.bfloat16)
        row = torch.ones(1, 64, device="cuda", dtype=x.dtype)
        self.assertTrue(M._supported(x, row, row))
        for args in (
            (x.transpose(1, 2), row, row),
            (x.float(), row.float(), row.float()),
            (x, row.float(), row),
            (x, row.cpu(), row),
            (x[:, :0], row, row),
            (x[..., :63], row[:, :63], row[:, :63]),
            (x, torch.ones(65, device="cuda", dtype=x.dtype)[1:].view(1, 64), row),
        ):
            self.assertFalse(M._supported(*args))
            fallback = Mock(return_value=object())
            self.assertIs(M.around_modulate(fallback, *args), fallback.return_value)
            fallback.assert_called_once_with(*args)

    def test_installed_custom_op_and_model_gate(self):
        from sglang.kernels.ops.diffusion.modulate import modulate_scale_shift_jit as upstream
        from sglang.multimodal_gen.runtime.models.dits import ltx_2
        from sgl_kernel import modulate_scale_shift_triton as kernel

        self.assertTrue(M._INSTALLED)
        before = upstream.can_use_modulate_scale_shift_cuda
        op = upstream.modulate_scale_shift_cuda
        M.install()
        self.assertIs(upstream.can_use_modulate_scale_shift_cuda, before)
        self.assertIs(upstream.modulate_scale_shift_cuda, op)
        x = torch.randn(1, 251, 2048, device="cuda", dtype=torch.bfloat16)
        row = torch.randn(1, 2048, device="cuda", dtype=x.dtype)
        self.assertTrue(before(x, row, row))
        with patch.object(kernel, "modulate_scale_shift", wraps=kernel.modulate_scale_shift) as call:
            out = op(x, row, row)
            self.assertEqual(call.call_count, 1)
            result = ltx_2._ltx2_modulate(x, row[:, None], row[:, None])
            self.assertGreater(call.call_count, 1)
        ref = x * (1 + row[:, None]) + row[:, None]
        self.assertTrue(torch.equal(out, ref))
        self.assertTrue(torch.equal(result, ref))
        self.assertTrue(ltx_2._LTX2_MODULATE.verified)

    def test_graph_replay_uses_new_inputs(self):
        from sgl_kernel.modulate_scale_shift_triton import modulate_scale_shift

        x = torch.randn(1, 17, 64, device="cuda", dtype=torch.bfloat16)
        row = torch.randn(1, 64, device="cuda", dtype=x.dtype)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            modulate_scale_shift(x, row, row)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = modulate_scale_shift(x, row, row)
        for value in (0.25, -1.0):
            x.fill_(value)
            row.add_(0.125)
            graph.replay()
            self.assertTrue(torch.equal(out, x * (1 + row[:, None]) + row[:, None]))


if __name__ == "__main__":
    unittest.main()
