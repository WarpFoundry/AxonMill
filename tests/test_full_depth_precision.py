import importlib.util
import unittest


@unittest.skipUnless(
    importlib.util.find_spec("triton"), "requires the CUDA worker environment"
)
class PrecisionTest(unittest.TestCase):
    def test_small_fp8_rows_use_the_packaged_weight_values(self):
        import torch
        from axonmill.runtime.fp8 import FP8Linear

        codes = (
            torch.arange(-8, 8, dtype=torch.float32)
            .reshape(2, 8)
            .to(torch.float8_e4m3fn)
        )
        scale = torch.tensor([0.37])
        op = FP8Linear(codes, scale, "bf16-cache")
        hidden = torch.ones(4, 1, 8, dtype=torch.bfloat16)
        expected = torch.nn.functional.linear(
            hidden, (codes.float() * scale).bfloat16()
        )
        torch.testing.assert_close(op(hidden), expected, rtol=0, atol=0)

    def test_packed_head_matches_explicit_dequantization_for_both_paths(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        from axonmill.plugins.vocab_int4 import pack
        from axonmill.runtime.vocab_int4 import VocabHead

        gen = torch.Generator().manual_seed(117)
        weight = torch.randn(73, 192, generator=gen).bfloat16()
        packed = pack(weight, 32)
        codes = packed["codes"]
        pair = torch.stack((codes & 15, codes >> 4), -1).flatten(1)
        dequant = (
            ((pair.float() - 8) * packed["scales"].repeat_interleave(32, -1))
            .bfloat16()
            .cuda()
        )
        op = VocabHead(codes.cuda(), packed["scales"].cuda(), 32)
        for rows in (1, 4, 5, 37):
            x = torch.randn(rows, 192, generator=gen).bfloat16().cuda()
            with self.subTest(rows=rows):
                torch.testing.assert_close(
                    op(x), torch.nn.functional.linear(x, dequant), atol=0.125, rtol=0.01
                )
