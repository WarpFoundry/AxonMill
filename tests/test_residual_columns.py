import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torchao"), "requires the CUDA quantization worker")
class ResidualColumnTest(unittest.TestCase):
    def test_extended_activation_layout_and_tail_rows(self):
        import torch

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("requires SM120")
        from axonmill.runtime.residual_columns import encode
        from evidence.fivefold.activation_fit import quantized_inputs, unpack

        rng = torch.Generator(device="cuda").manual_seed(843)
        width = 512
        groups = torch.tensor([0, 2, 7, 12, 15, 23, 28, 31], device="cuda", dtype=torch.int32)
        cols = (groups[:, None] * 16 + torch.arange(16, device="cuda")).flatten().long()
        for batch, tokens in ((1, 1), (1, 137), (4, 33)):
            src = torch.randn(batch, tokens, 2 * width, device="cuda", generator=rng, dtype=torch.bfloat16)
            src.reshape(-1, 2 * width)[::7] = 0
            a, s = encode(src, groups)
            decoded = unpack(a, s.view(torch.float8_e4m3fn), src.new_tensor([1 / 16], dtype=torch.float32))
            g, u = src.view(-1, 2 * width).chunk(2, -1)
            x = torch.nn.functional.silu(g) * u
            q = quantized_inputs(x)
            expected = torch.cat(
                (q, q[:, cols], quantized_inputs((x.float()[:, cols] - q[:, cols]).bfloat16().contiguous())),
                1,
            )
            self.assertTrue(torch.equal(decoded[: len(x)], expected))
            self.assertEqual(decoded[len(x) :].count_nonzero().item(), 0)
