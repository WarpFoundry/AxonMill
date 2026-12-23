import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("triton"), "requires the CUDA kernel environment")
@unittest.skipUnless(importlib.util.find_spec("torchao"), "requires the gpu-tests extra")
class HardwarePackTest(unittest.TestCase):
    def test_codes_and_padded_scales_at_rounding_boundaries(self):
        import torch

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("requires SM120")
        from axonmill.runtime.adaptive_fp4_input import quantize_nvfp4_triton_kernel
        from axonmill.runtime.hardware_fp4_pack import _pack

        rng = torch.Generator(device="cuda").manual_seed(29)
        midpoints = torch.tensor(
            [0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0],
            device="cuda",
            dtype=torch.bfloat16,
        )
        for m, gain in ((123, 0.03125), (512, 0.00137)):
            k = 1024
            rows = ((m + 127) // 128) * 128
            scale = torch.tensor([gain], device="cuda")
            x = torch.randn(m, k, generator=rng, device="cuda", dtype=torch.bfloat16)
            x[::3] = midpoints.repeat(k // 16)
            x[1::7] = 0
            x[2::9] *= 0.00001
            x[4::11] *= 128
            codes = torch.empty(m, k // 2, device="cuda", dtype=torch.uint8)
            scales = torch.empty(rows, k // 16, device="cuda", dtype=torch.uint8)
            quantize_nvfp4_triton_kernel[(k // 64, rows // 128)](
                x,
                scale,
                codes,
                scales.view(torch.float8_e4m3fn),
                *x.stride(),
                m,
                k,
                USE_TENSOR_SCALE=True,
                MASK_SCALES=(m != rows),
            )
            expected = codes.clone(), scales.clone()
            codes.fill_(255)
            scales.fill_(255)
            _pack[(rows // 8, k // 128)](x, scale, codes, scales, m, k, 8, 128, num_warps=4)
            self.assertTrue(torch.equal(codes, expected[0]))
            self.assertTrue(torch.equal(scales, expected[1]))
