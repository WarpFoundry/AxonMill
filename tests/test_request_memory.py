import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("fla"), "requires the FLA CUDA worker")
class RequestMemoryTest(unittest.TestCase):
    def test_graph_replays_across_requests(self):
        import torch
        from fla.ops.gated_delta_rule.fused_recurrent import fused_recurrent_gated_delta_rule_fwd
        from axonmill.runtime.gdn_indirect import RequestMemory

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        generator = torch.Generator(device="cuda").manual_seed(41)

        def random(shape):
            return torch.randn(shape, device="cuda", generator=generator).bfloat16()

        q, k, v = [random((4, 1, 2, 128)) for _ in range(3)]
        g = -random(q.shape[:-1]).float().abs()
        beta = random(q.shape[:-1]).sigmoid()
        out = torch.empty_like(v)
        for dtype in (torch.bfloat16, torch.float32):
            states = [random((4, 2, 128, 128)).to(dtype) for _ in range(2)]
            memory = RequestMemory(states[0])
            memory(q, k, v, g, beta, out)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                memory(q, k, v, g, beta, out)
            for lane in (1, 0, 0, 1):
                other_before = states[1 - lane].clone()
                ref, update = fused_recurrent_gated_delta_rule_fwd(
                    q, k, v, g=g, beta=beta, scale=128 ** -0.5,
                    initial_state=states[lane].float(), output_final_state=True,
                    use_qk_l2norm_in_kernel=True,
                )
                memory.select(states[lane])
                graph.replay()
                # FMA choices in the one-step specialization can differ at a BF16 rounding tie.
                torch.testing.assert_close(out, ref, atol=2e-6, rtol=0.008)
                if dtype == torch.bfloat16:
                    torch.testing.assert_close(states[lane], update.to(dtype), atol=2e-6, rtol=0.008)
                else:
                    torch.testing.assert_close(states[lane], update, atol=3e-7, rtol=1e-5)
                torch.testing.assert_close(states[1 - lane], other_before, atol=0, rtol=0)

    def test_convolution_keeps_each_request_state_in_its_original_layout(self):
        import torch
        from axonmill.runtime.gdn_decode_kernels import conv_qkv
        from axonmill.runtime.gdn_indirect import RequestMemory

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        gen = torch.Generator(device="cuda").manual_seed(71)
        def random(*shape):
            return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=gen)

        batch, width, taps = 4, 128, 4
        inputs = random(batch, 3 * width)
        weights = random(3 * width, taps)
        for channel_major in (True, False):
            states = [random(batch, 3 * width, taps) if channel_major
                      else random(batch, taps, 3 * width).transpose(1, 2) for _ in range(2)]
            outputs = [random(batch, width) for _ in range(3)]
            slot = RequestMemory(states[0])
            def step():
                conv_qkv[(1, 3, batch)](inputs, weights, slot.slot, *outputs, width, taps,
                                         *slot.scratch.stride(), 128, True)
            step()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                step()
            for lane in (0, 1, 0):
                original = states[1-lane].clone()
                expected = torch.cat((states[lane][:, :, 1:], inputs.unsqueeze(-1)), -1)
                direct = states[lane].clone()
                reference = [torch.empty_like(t) for t in outputs]
                conv_qkv[(1, 3, batch)](inputs, weights, direct, *reference, width, taps,
                                         *direct.stride(), 128)
                slot.select(states[lane])
                graph.replay()
                torch.testing.assert_close(states[lane], expected, rtol=0, atol=0)
                torch.testing.assert_close(states[1-lane], original, rtol=0, atol=0)
                for got, want in zip(outputs, reference):
                    torch.testing.assert_close(got, want, rtol=0, atol=0)

    def test_single_lane_graph_key_ignores_unused_batch_stride(self):
        import torch
        from axonmill.runtime.gdn_block_graph import conv_layout

        for strides in ((4, 1), (1, 384)):
            for prefix in (192, 193, 256, 383, 384, 1024):
                state = torch.empty_strided((1, 384, 4), (prefix * 384, *strides), dtype=torch.bfloat16)
                self.assertEqual(conv_layout(state, 1, 384, 4), strides)
        unusual = torch.empty_strided((4, 384, 4), (2048, 4, 1), dtype=torch.bfloat16)
        self.assertIsNone(conv_layout(unusual, 4, 384, 4))


@unittest.skipUnless(importlib.util.find_spec("fla"), "requires the FLA CUDA worker")
class GridContractTest(unittest.TestCase):
    def test_kernel_grid_is_bound_to_the_fla_abi(self):
        from axonmill.runtime.gdn_indirect import _launch_grid

        self.assertEqual(_launch_grid("0.5.2", 16, 8), (16, 8))
        self.assertEqual(_launch_grid("0.6.2", 16, 8), (128,))
        with self.assertRaisesRegex(ValueError, "unverified"):
            _launch_grid("unknown", 16, 8)
