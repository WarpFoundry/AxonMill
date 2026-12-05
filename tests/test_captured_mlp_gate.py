import unittest


class CapturedGateTest(unittest.TestCase):
    def test_all_bfloat16_gate_values_retain_intermediate_rounding(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        import triton
        from axonmill.runtime.captured_mlp_gate import _activate, silu_table

        gate = torch.arange(65536, dtype=torch.int32, device="cuda").short().view(torch.bfloat16).view(256, 256)
        table = silu_table(gate.device)
        for up in (torch.full_like(gate, 1.125), torch.flip(gate, [0, 1])):
            packed = torch.cat((gate, up), dim=-1)
            out = torch.empty_like(gate)
            _activate[(triton.cdiv(out.numel(), 256),)](packed, table, out, out.numel(), 256, 256)
            torch.testing.assert_close(out, torch.nn.functional.silu(gate) * up, rtol=0, atol=0, equal_nan=True)
