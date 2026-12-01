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


@unittest.skipUnless(importlib.util.find_spec("fla"), "requires the FLA CUDA worker")
class GatedPrefillTest(unittest.TestCase):
    def test_recurrent_gate_encoding_matches_fla_and_zeroes_tail(self):
        import torch
        from fla.modules import FusedRMSNormGated
        from axonmill.runtime.gdn_prefill_precision import encode_output

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        rng = torch.Generator(device="cuda").manual_seed(44)
        heads, dim = 16, 128
        norm = FusedRMSNormGated(dim, eps=1e-6, activation="swish").to("cuda", torch.bfloat16)
        with torch.inference_mode():
            for batch, length in ((1, 65), (4, 297), (1, 1024)):
                shape = (batch, length, heads, dim)
                x, gate = [torch.randn(shape, generator=rng, device="cuda", dtype=torch.bfloat16)
                           for _ in range(2)]
                expected = norm(x.reshape(-1, dim), gate.reshape(-1, dim)).reshape(batch * length, -1)
                expected = (expected.float() * 4).clamp(-448, 448).to(torch.float8_e4m3fn)
                actual = encode_output(x, gate, norm).view(torch.uint8)
                self.assertTrue(torch.equal(actual[:batch * length], expected.view(torch.uint8)))
                self.assertEqual(actual[batch * length:].count_nonzero().item(), 0)
