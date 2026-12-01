import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("triton"), "requires the CUDA worker")
class SplitDecodeTest(unittest.TestCase):
    def test_grouped_masked_cached_queries_across_token_tiles(self):
        import torch
        from torch.nn import functional as F
        from axonmill.runtime.split_decode import attend_one

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        rng = torch.Generator(device="cuda").manual_seed(67)
        for batch, length in ((1, 1), (4, 31), (4, 32), (4, 77), (4, 1029)):
            def sample(h, t):
                return torch.randn((batch, h, t, 128), generator=rng, device="cuda").bfloat16()
            q, k, v = sample(8, 1), sample(2, length), sample(2, length)
            allowed = torch.rand((batch, 1, 1, length), generator=rng, device="cuda") > 0.4
            allowed[0] = False
            additive = torch.zeros_like(allowed, dtype=torch.float32).masked_fill_(~allowed, -torch.inf)
            for mask in (None, allowed, additive):
                result = attend_one(q, k, v, mask, 128 ** -0.5)
                ref = F.scaled_dot_product_attention(q.float(), k.float().repeat_interleave(4, 1),
                                                      v.float().repeat_interleave(4, 1), attn_mask=mask)
                torch.testing.assert_close(result.float(), ref.transpose(1, 2), rtol=0.006, atol=0.004)
