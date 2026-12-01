import importlib.util
import unittest


@unittest.skipUnless(
    importlib.util.find_spec("triton") and importlib.util.find_spec("torch"),
    "requires the CUDA worker",
)
class DecodeKernelsTest(unittest.TestCase):
    def test_state_updates_and_gated_head_normalization(self):
        import torch
        from torch.nn import functional as F

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            self.skipTest("requires BF16 CUDA support")
        from axonmill.runtime.gdn_decode_kernels import conv_qkv, gated_rms

        generator = torch.Generator(device="cuda").manual_seed(17)

        def random(*shape):
            return torch.randn(shape, device="cuda", generator=generator).bfloat16()

        width, heads, taps = 256, 2, 4
        kernel = random(3 * width, 1, taps)
        weight = random(width // heads)
        for batch in (1, 4):
            state = random(batch, 3 * width, taps)
            q, k, v = [random(batch, 1, heads, width // heads) for _ in range(3)]
            for _ in range(3):
                token = random(batch, 3 * width)
                expected_state = torch.cat((state[:, :, 1:], token.unsqueeze(-1)), -1)
                expected = F.silu(F.conv1d(expected_state, kernel, groups=3 * width))
                conv_qkv[(2, 3, batch)](
                    token, kernel, state, q, k, v, width, taps, *state.stride(), 128
                )
                torch.testing.assert_close(state, expected_state, rtol=0, atol=0)
                actual = torch.cat((q.flatten(1), k.flatten(1), v.flatten(1)), dim=-1)
                torch.testing.assert_close(actual, expected.squeeze(-1), rtol=0.008, atol=0.0001)

            out = torch.empty_like(v)
            z = random(*v.shape)
            gated_rms[(batch * heads,)](
                v, z, weight, out, width // heads, 1e-6, width // heads, enable_fp_fusion=False
            )
            x = v.float()
            norm = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
            expected = (norm * weight.float() * F.silu(z.float())).bfloat16()
            torch.testing.assert_close(out, expected, rtol=0.008, atol=0.0001)
