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

    def test_grouped_decode_views_and_compact_gates(self):
        import torch
        from torch.nn import functional as F
        from axonmill.runtime.gdn_decode_kernels import conv_qkv, gated_rms, project_gates

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            self.skipTest("requires BF16 CUDA support")
        rng = torch.Generator(device="cuda").manual_seed(82)

        def sample(*shape):
            return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rng)

        heads, dim, hidden = 4, 64, 1024
        channels = heads * dim
        for batch in (1, 4):
            packed, z = sample(batch, 1, 4 * channels).split([3 * channels, channels], -1)
            weights = sample(3 * channels, 1, 4)
            state = sample(batch, 3 * channels, 4)
            original = state.clone()
            expected = [sample(batch, heads, dim) for _ in range(3)]
            actual = [torch.empty_like(t) for t in expected]
            conv_qkv[(2, 3, batch)](packed.contiguous(), weights, original, *expected, channels, 4,
                                    *original.stride(), 128)
            conv_qkv[(2, 3, batch)](packed, weights, state, *actual, channels, 4,
                                    *state.stride(), 128, False, packed.stride(0))
            self.assertTrue(torch.equal(original, state))
            for left, right in zip(expected, actual):
                self.assertTrue(torch.equal(left, right))
            gain = sample(dim)
            before, after = (torch.empty_like(actual[0]) for _ in range(2))
            gated_rms[(batch * heads,)](actual[0], z.contiguous(), gain, before, dim, 1e-6, dim)
            gated_rms[(batch * heads,)](actual[0], z, gain, after, dim, 1e-6, dim, heads, z.stride(0))
            self.assertTrue(torch.equal(before, after))

            x = sample(batch, hidden)
            wa, wb = [sample(heads, hidden) / hidden ** 0.5 for _ in range(2)]
            bias = sample(heads)
            decay = -sample(heads).float().exp()
            beta = sample(batch, heads)
            gate = beta.float()
            project_gates[(heads, batch)](x, wa, wb, decay, bias, beta, gate, hidden, heads, hidden,
                                          enable_fp_fusion=False)
            torch.testing.assert_close(beta, F.linear(x, wb).sigmoid(), rtol=0.008, atol=1e-4)
            torch.testing.assert_close(gate, decay * F.softplus(F.linear(x, wa).float() + bias),
                                       rtol=0.008, atol=1e-4)

    def test_paired_snapshot_gates_replay_into_owned_buffers(self):
        import torch
        from axonmill.runtime.gdn_gates import gates_into

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            self.skipTest("requires BF16 CUDA support")
        heads = 16
        bias = torch.linspace(-2, 2, heads, device="cuda").bfloat16()
        decay = -torch.linspace(0.25, 2, heads, device="cuda")
        for batch, width in ((1, 1), (1, 4), (3, 17)):
            values = torch.empty(batch, width, heads, 2, device="cuda", dtype=torch.bfloat16)
            a, b = values.unbind(-1)
            beta = torch.empty_like(b, memory_format=torch.contiguous_format)
            g = torch.empty(beta.shape, device="cuda")
            values.zero_()
            gates_into(a, b, decay, bias, beta, g)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                gates_into(a, b, decay, bias, beta, g)
            for direction in (1, -1):
                source = torch.linspace(-32, 32, values.numel(), device="cuda")
                values.copy_(direction * source.reshape_as(values))
                graph.replay()
                torch.testing.assert_close(beta, b.sigmoid(), rtol=0, atol=0)
                expected = decay * torch.nn.functional.softplus(a.float() + bias)
                torch.testing.assert_close(g, expected, rtol=3e-7, atol=0)
