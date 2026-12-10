import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import torch


PATH = Path(__file__).resolve().parents[2] / "sgl_kernel/dsv41_int8.py"
spec = importlib.util.spec_from_file_location("dsv41_int8_native_test", PATH)
N = importlib.util.module_from_spec(spec)
spec.loader.exec_module(N)


def check_quantized(x, q, scales):
    values = x.cpu().double()
    maximum = values.abs().amax(-1, keepdim=True).clamp_min(1e-10)
    scaled = values * (127. / maximum)
    rounded = scaled.sign() * (scaled.abs() + .5).floor()
    uncertainty = 4 * torch.finfo(torch.float32).eps * 127
    ambiguous = (scaled.abs().frac() - .5).abs() <= uncertainty
    actual = q.cpu().double()
    assert torch.all(ambiguous | (actual == rounded))
    assert torch.all((actual - scaled).abs() <= .5 + uncertainty)
    torch.testing.assert_close(scales.cpu().double(), maximum / 127., rtol=2e-7, atol=0)
    return q.cpu()


class NativeABI(unittest.TestCase):
    def tearDown(self):
        N.load_native.cache_clear()

    def test_complete_abi_is_reused_without_compilation(self):
        with patch.object(N, "_registered", return_value=list(N.OPERATORS)):
            self.assertIs(N.load_native(), torch.ops.sgl_kernel)

    def test_partial_abi_is_rejected_before_duplicate_registration(self):
        with patch.object(N, "_registered", return_value=[N.OPERATORS[0]]):
            with self.assertRaisesRegex(RuntimeError, "Partial.*dsv41_int8_gemm_out"):
                N.load_native()

    def test_cpu_is_rejected_at_call_time(self):
        with patch.object(N, "_registered", return_value=[]), patch.object(torch.version, "hip", None):
            with self.assertRaisesRegex(RuntimeError, "requires HIP"):
                N.load_native()

    def test_cold_graph_cannot_compile(self):
        with patch.object(N, "_registered", return_value=[]), patch.object(torch.version, "hip", "test"), patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "before graph capture"):
                N.load_native()

    def test_quantizer_oracle_rejects_wrong_integers_outside_half_ties(self):
        x = torch.tensor([[[127., 0., 1., 2.5, -2.5]]])
        q = torch.tensor([[[127, 0, 1, 2, -3]]], dtype=torch.int8)
        scale = torch.ones(1, 1, 1)
        check_quantized(x, q, scale)
        for index, value in [(2, 2), (3, 4), (4, -4)]:
            invalid = q.clone()
            invalid[0, 0, index] = value
            with self.subTest(index=index), self.assertRaises(AssertionError):
                check_quantized(x, invalid, scale)

    @unittest.skipUnless(torch.version.hip is not None and torch.cuda.is_available(), "HIP device required")
    def test_quant_gemm_packed_and_changed_input_graph(self):
        ops = N.load_native()
        torch.manual_seed(52)
        device = torch.device("cuda", torch.cuda.current_device())
        m, g, k, n = 5, 1, 256, 128
        x = torch.randn(m, g, k, device=device, dtype=torch.bfloat16)
        w = torch.randint(-32, 32, (g * n, k), device=device, dtype=torch.int8)
        ws = torch.rand(g * n, 1, device=device) * .005 + .001
        q = torch.empty_like(x, dtype=torch.int8)
        xs = torch.empty((m, g, 1), device=device)
        raw = torch.empty((m, g, n), device=device, dtype=torch.int32)
        y = torch.empty_like(raw, dtype=torch.float32)
        packed = w.t().contiguous().reshape(1, 1, -1)
        plan = ops.dsv41_int8_prepare(packed, m, g, n, k, 1, n, n * k, k, False, "")

        def run():
            ops.dsv41_int8_quantize_out(x, q, xs)
            ops.dsv41_int8_gemm_packed(q, packed, raw, plan)
            ops.dsv41_int8_scale_packed(raw, xs, ws, y, g, 1, False, 0)

        def check():
            validated_q = check_quantized(x, q, xs)
            integers = (validated_q[:, 0].int() @ w.cpu().int().t()).unsqueeze(1)
            torch.testing.assert_close(raw.cpu(), integers, rtol=0, atol=0)
            ref = (integers.float() * xs.cpu()) * ws.cpu().t().unsqueeze(0)
            torch.testing.assert_close(y.cpu(), ref, rtol=2e-6, atol=2e-6)

        run()
        check()
        raw_unpacked = torch.empty_like(raw)
        ops.dsv41_int8_gemm_out(q, w, raw_unpacked, g, 0, False, 0)
        torch.testing.assert_close(raw, raw_unpacked, rtol=0, atol=0)
        with self.assertRaises(RuntimeError):
            ops.dsv41_int8_gemm_packed(q.float(), packed, raw, plan)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        for scale in (0., .25, 2.):
            x.copy_(torch.randn_like(x) * scale)
            graph.replay()
            torch.cuda.synchronize()
            check()


if __name__ == "__main__":
    unittest.main()
