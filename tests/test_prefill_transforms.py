import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("triton"), "requires the CUDA worker")
class PrefillTransformsTest(unittest.TestCase):
    def test_rotation_preserves_products_and_packed_attention_preserves_valid_rows(self):
        import torch
        from torch.nn import functional as F
        from axonmill.runtime.block_rotation import rotate
        from axonmill.runtime.varlen_attention import left_padding, attend

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        generator = torch.Generator(device="cuda").manual_seed(57)

        def random(shape):
            return torch.randn(shape, generator=generator, device="cuda")

        x, w = random((7, 48)), random((13, 48))
        signs = random((48,)).sign().to(torch.int8)
        torch.testing.assert_close(rotate(x, signs) @ rotate(w, signs).T, x @ w.T,
                                   rtol=1e-5, atol=1e-5)
        width = 29
        q, k, v = [random((4, heads, width, 64)).bfloat16() for heads in (4, 2, 2)]
        for lengths in ([5, 29, 11, 17], [29] * 4):
            mask = torch.arange(width, device="cuda")[None, :] >= width - torch.tensor(lengths, device="cuda")[:, None]
            result = attend(left_padding(mask), q, k, v, 0.125)
            for lane, length in enumerate(lengths):
                qs, ks, vs = [t[lane:lane+1, :, -length:] for t in (q, k, v)]
                reference = F.scaled_dot_product_attention(qs.float(), ks.repeat_interleave(2, 1).float(),
                                                            vs.repeat_interleave(2, 1).float(), is_causal=True)
                torch.testing.assert_close(result[lane, -length:].float(), reference[0].transpose(0, 1),
                                           atol=0.012, rtol=0.015)
