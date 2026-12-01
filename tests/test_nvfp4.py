import importlib.util
import unittest


class NVFP4Test(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("torchao"), "requires the NVFP4 worker"
    )
    def test_packed_linear_preserves_representable_values_at_ragged_shapes(self):
        import torch

        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[
            0
        ] not in (10, 12):
            self.skipTest("requires a Blackwell GPU")
        from axonmill.runtime.nvfp4 import NVFP4Linear, pack

        # Include the local maximum in every block. Exact values expose nibble
        # order, scale layout and padding mistakes independently of quantization noise.
        gen = torch.Generator().manual_seed(42)
        vals = torch.tensor([-6, -4, -3, -2, -1, -0.5, 0, 0.5, 1, 2, 3, 4, 6])

        def matrix(n):
            x = vals[torch.randint(len(vals), (n, 256), generator=gen)]
            x[:, ::16] = 6
            return x.to("cuda", torch.bfloat16)

        w = matrix(192) * 0.0625
        packed = {k: v.cuda() for k, v in pack(w).items()}
        for cache_decode in (False, True):
            linear = NVFP4Linear(**packed, cache_decode=cache_decode)
            for rows in (1, 4, 129):
                x = matrix(rows)
                torch.testing.assert_close(linear(x), x @ w.T, rtol=0.009, atol=0.125)
