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
