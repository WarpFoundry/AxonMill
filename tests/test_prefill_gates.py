import unittest

import torch


class PrefillGatesTest(unittest.TestCase):
    def test_uneven_batch_and_replayed_inputs_follow_the_two_bf16_projections(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("requires an SM120 GPU")
        from types import SimpleNamespace
        from axonmill.runtime.prefill_gates import prepare

        # Match the fused kernel's FP32 accumulator before rounding to BF16.
        matmul = torch.backends.cuda.matmul
        self.addCleanup(setattr, matmul, "allow_bf16_reduced_precision_reduction",
                        matmul.allow_bf16_reduced_precision_reduction)
        matmul.allow_bf16_reduced_precision_reduction = False
        rng = torch.Generator(device="cuda").manual_seed(712)
        def sample(*shape):
            return torch.randn(shape, generator=rng, device="cuda").bfloat16()
        opts = dict(device="cuda", dtype=torch.bfloat16, bias=False)
        layer = SimpleNamespace(in_proj_a=torch.nn.Linear(1024, 16, **opts),
                                in_proj_b=torch.nn.Linear(1024, 16, **opts),
                                A_log=sample(16), dt_bias=sample(16))
        with torch.inference_mode():
            project = prepare(layer, warm=True)
            for b, t in ((1, 73), (4, 259), (4, 513)):
                x = sample(b, t, 1024)
                beta, g = project(x)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    project(x, beta, g)
                x.copy_(sample(b, t, 1024))
                graph.replay()
                expected = (layer.in_proj_b(x).sigmoid().float(),
                            -layer.A_log.float().exp() * torch.nn.functional.softplus(layer.in_proj_a(x).float() + layer.dt_bias))
                for actual, ref in zip((beta, g), expected, strict=True):
                    self.assertLess(((actual-ref).norm()/ref.norm()).item(), 4e-4)
