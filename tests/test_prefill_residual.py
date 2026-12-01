import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("triton"), "requires the CUDA worker environment")
class ResidualEncodingTest(unittest.TestCase):
    def test_preserves_both_bf16_rounding_boundaries_and_zero_padding(self):
        import torch
        import triton
        from axonmill.runtime.fp8 import _encode
        from axonmill.runtime.norm import _rms
        from axonmill.runtime.prefill_residual import encode

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        generator = torch.Generator(device="cuda").manual_seed(511)
        for batch, length, width in [(1, 297, 1024), (4, 303, 1024), (1, 64, 640)]:
            shape = (batch, length, width)
            x, delta = [torch.randn(shape, generator=generator, device="cuda", dtype=torch.bfloat16)
                        for _ in range(2)]
            gain = torch.randn(width, generator=generator, device="cuda")
            summed, codes = encode(x, delta, gain, 1e-6)
            reference = x + delta
            normalized = torch.empty_like(reference)
            expected = torch.empty_like(codes)
            _rms[(batch * length,)](reference, gain, normalized, width, 1e-6,
                                    triton.next_power_of_2(width), enable_fp_fusion=False)
            _encode[(triton.cdiv(codes.numel(), 512),)](
                normalized, expected.view(torch.uint8), x.numel(), codes.numel(), 512)
            self.assertTrue(torch.equal(summed, reference))
            self.assertTrue(torch.equal(codes.view(torch.uint8), expected.view(torch.uint8)))

    def test_captured_prefix_keeps_residual_and_recurrent_gate_inputs(self):
        if not importlib.util.find_spec("flashinfer"):
            self.skipTest("requires the FlashInfer prefix backend")
        import torch
        import triton
        from axonmill.runtime.fp8 import _encode
        from axonmill.runtime.norm import _rms
        from axonmill.runtime.text_prefill import _prefix_norm_encode

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        rng = torch.Generator(device="cuda").manual_seed(385)
        for rows, width in ((320, 1024), (64, 640)):
            def inputs():
                return torch.randn((rows, width), generator=rng, device="cuda", dtype=torch.bfloat16)
            x, delta = inputs(), inputs()
            gain = torch.randn(width, generator=rng, device="cuda")
            for add, keep in ((False, False), (False, True), (True, False)):
                residual = x.clone()
                expected_x = x + delta if add else x
                h = torch.full_like(x, 63.)
                reference = torch.empty_like(h)
                codes = torch.empty_like(x, dtype=torch.uint8)
                expected_codes = torch.empty_like(codes)
                block = triton.next_power_of_2(width)
                _rms[(rows,)](expected_x, gain, reference, width, 1e-6, block, enable_fp_fusion=False)
                _encode[(triton.cdiv(x.numel(), 512),)](reference, expected_codes, x.numel(), x.numel(), 512)
                _prefix_norm_encode[(rows,)](residual, delta, gain, h, codes, width, 1e-6,
                                             add, keep, block, enable_fp_fusion=False)
                self.assertTrue(torch.equal(residual, expected_x))
                self.assertTrue(torch.equal(codes, expected_codes))
                self.assertTrue(torch.equal(h, reference) if keep else bool((h == 63.).all()))
