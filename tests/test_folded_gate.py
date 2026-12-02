import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torchao"), "requires the CUDA quantization worker")
class FoldedGateTest(unittest.TestCase):
    def test_fused_latent_encoding_matches_an_independent_dense_projection(self):
        import torch
        import triton

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("requires SM120")
        from axonmill.runtime.folded_gate import _input
        from evidence.fivefold.activation_fit import unpack

        rng = torch.Generator(device="cuda").manual_seed(1931)
        width, rank = 1024, 32
        w = torch.randn(width, rank, device="cuda", generator=rng, dtype=torch.bfloat16) * 0.03
        gain = w.new_tensor([0.004], dtype=torch.float32)
        for m in (35, 320):
            x = torch.randn(m, width, device="cuda", generator=rng, dtype=w.dtype)
            x[::11] = 0
            reference = x @ w
            stride = width + 4 * rank
            padded = triton.cdiv(m, 128) * 128
            physical = triton.cdiv(m, 16) * 16
            a = x.new_empty(physical, stride // 2, dtype=torch.uint8)
            scales = a.new_empty(padded * (stride // 16))
            _input[(padded // 16, width // 128 + 1)](
                x,
                w,
                x,
                gain,
                a,
                scales,
                m,
                physical,
                width,
                rank,
                64.0,
                16,
                128,
                False,
                4,
                num_warps=4,
                enable_fp_fusion=False,
            )
            decoded = unpack(a, scales.view(torch.float8_e4m3fn), gain.new_ones(1))
            high, low, high2, low2 = decoded[:m, width:].split(rank, -1)
            self.assertTrue(torch.equal(high, high2))
            self.assertTrue(torch.equal(low, low2))
            error = ((high + low) / 64 - reference.float()).norm() / reference.float().norm()
            self.assertLess(error.item(), 0.015)
            self.assertEqual(decoded[m:].count_nonzero().item(), 0)
