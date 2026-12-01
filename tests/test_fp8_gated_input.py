import importlib.util
import unittest


@unittest.skipUnless(
    importlib.util.find_spec("triton") and importlib.util.find_spec("torch"),
    "requires the CUDA worker",
)
class GatedInputTest(unittest.TestCase):
    def test_packed_rows_keep_bf16_rounding_and_zero_the_padding(self):
        import torch

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
            self.skipTest("requires FP8 CUDA support")

        import triton
        from axonmill.runtime.fp8 import _swiglu_encode

        rows, width, padded = 19, 384, 32
        generator = torch.Generator(device="cuda").manual_seed(39)
        pair = torch.randn(rows, 2 * width, generator=generator, device="cuda").bfloat16()
        codes = torch.full((padded, width), 255, dtype=torch.uint8, device="cuda")
        _swiglu_encode[(padded, triton.cdiv(width, 256))](pair, codes, rows, width, 256)
        gate, up = pair.chunk(2, -1)
        product = torch.nn.functional.silu(gate) * up
        expected = (product.float() * 4).clamp(-448, 448).to(torch.float8_e4m3fn)
        torch.testing.assert_close(codes[:rows], expected.view(torch.uint8), rtol=0, atol=0)
        self.assertEqual(codes[rows:].count_nonzero().item(), 0)
