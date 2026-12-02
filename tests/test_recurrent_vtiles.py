import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("flashinfer"), "requires the GPU measurement worker")
class DynamicRecurrenceTest(unittest.TestCase):
    def test_replayed_final_state_ignores_stale_suffix(self):
        import torch
        from torch.nn.functional import normalize

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("requires SM120")
        from axonmill.runtime.recurrent_vtiles import schedule

        rng = torch.Generator(device="cuda").manual_seed(65039)
        width, heads = 96, 2
        def normal():
            return torch.randn(width, heads, 128, device="cuda", generator=rng)
        q = normalize(normal(), dim=-1).bfloat16()
        k = normalize(normal(), dim=-1).bfloat16()
        v = normal().bfloat16()
        gate = -torch.rand(width, heads, device="cuda", generator=rng) / 8
        beta = torch.rand_like(gate)
        live = torch.tensor([width], device="cuda")
        work_g, work_b = gate.clone(), beta.clone()
        run = schedule(q.device, heads, width, 64)
        def call():
            work_g.copy_(gate)
            work_b.copy_(beta)
            return run(q, k, v, work_g, work_b, live)
        call()
        cap = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cap):
            out, state = call()
        for n in (96, 49, 65, 32, 95):
            live.fill_(n)
            cap.replay()
            # A separately planned recurrence sees only the real prefix.
            ref = schedule(q.device, heads, n, 64)
            y, h = ref(q[:n], k[:n], v[:n], gate[:n].clone(), beta[:n].clone(), live)
            torch.testing.assert_close(out[:n], y, rtol=0.002, atol=1e-4)
            torch.testing.assert_close(state, h, rtol=0.002, atol=1e-4)
