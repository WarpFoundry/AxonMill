import unittest

import torch

from axonmill.compilers.hybrid_export import reference_scan


def sequential(q, k, v, decay, beta):
    # An independent one-token update. No padding or triangular system.
    state = torch.zeros(q.size(0), q.size(2), q.size(3), v.size(3))
    output = []
    for i in range(q.size(1)):
        query, key = (x[:, i].float() for x in (q, k))
        query /= (query.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        key /= (key.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        state *= decay[:, i, :, None, None].exp()
        predicted = (key[..., None] * state).sum(-2)
        change = (v[:, i].float() - predicted) * beta[:, i, :, None]
        state += key[..., None] * change[..., None, :]
        output.append((query[..., None] * state).sum(-2) * q.size(-1) ** -0.5)
    return torch.stack(output, dim=1)


class ReferenceScanTest(unittest.TestCase):
    def test_block_boundaries_and_causality(self):
        rng = torch.Generator().manual_seed(351)
        shape = (2, 131, 3)
        q, k, v = (torch.randn(*shape, n, generator=rng).bfloat16() for n in (8, 8, 5))
        k[:, 63] = 0
        q[:, 65] = 0
        decay = -torch.rand(*shape, generator=rng)
        beta = torch.rand(*shape, generator=rng).bfloat16()
        expected = sequential(q, k, v, decay, beta)
        inputs = (q, k, v, decay, beta)
        for n in (1, 63, 64, 65, 128, 131):
            with self.subTest(n=n):
                prefix = [x[:, :n] for x in inputs]
                result = reference_scan(*prefix)
                self.assertEqual(result.dtype, v.dtype)
                self.assertTrue(result.is_contiguous())
                full = reference_scan(*(x.float() for x in prefix))
                torch.testing.assert_close(full, expected[:, :n], atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(result, full.bfloat16(), atol=0, rtol=0)

    def test_long_decay_is_causal(self):
        q = torch.ones(1, 65, 1, 4)
        decay = torch.full(q.shape[:-1], -1000.)
        args = q, q, q, decay, torch.ones_like(decay)
        self.assertTrue(reference_scan(*args).isfinite().all())
        with self.assertRaises(ValueError):
            reference_scan(*(x[:, :0] for x in args))
