import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torchao"), "requires the CUDA quantization worker")
class FusedDownTest(unittest.TestCase):
    def test_packed_codes_and_tile_scales(self):
        import torch
        from axonmill.runtime.nvfp4_down import encode
        from torchao.prototype.mx_formats.kernels import triton_quantize_nvfp4
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("requires SM120")
        rng = torch.Generator(device="cuda").manual_seed(47)
        for rows, width in ((16, 64), (129, 320), (513, 1024)):
            pair = torch.randn(rows, 2 * width, device="cuda", dtype=torch.bfloat16, generator=rng)
            # The torchao reference uses a zero scale for a zero group. Test
            # these groups separately, since zero codes represent zero either way.
            raw = torch.nn.functional.silu(pair[:, :width]) * pair[:, width:]
            padded = torch.nn.functional.pad(raw, (0, 0, 0, (-rows) % 16))
            blocks, codes = triton_quantize_nvfp4(padded * 16)
            actual, scales = encode(pair, 16)
            self.assertTrue(torch.equal(codes[:rows], actual[:rows]))
            logical = lambda s: s.view(torch.uint8).reshape(-1, width // 64, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(-1, width // 16)
            self.assertTrue(torch.equal(logical(blocks)[:rows], logical(scales)[:rows]))
            self.assertEqual(actual[rows:].count_nonzero().item(), 0)
        zeros = torch.zeros(65, 128, device="cuda", dtype=torch.bfloat16)
        q, _ = encode(zeros, 16)
        self.assertEqual(q.count_nonzero().item(), 0)
