import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("fla"), "requires the FLA CUDA worker")
class StackAttentionTest(unittest.TestCase):
    def test_pointer_cache_append_and_length_matched_reduction(self):
        import torch
        from axonmill.runtime.split_decode import attend_one
        from axonmill.runtime.stack_graph import _append, _read, _finish_live

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        batch, heads, kv, dim, cap = 4, 8, 2, 128, 2048
        generator = torch.Generator(device="cuda").manual_seed(19)
        def rand(*shape):
            return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
        query = rand(batch, heads, 1, dim)
        new = [rand(batch, kv, 1, dim) for _ in range(2)]
        banks = [rand(batch, kv, cap, dim) for _ in range(2)]
        slots = torch.tensor([b.data_ptr() for b in banks], device="cuda", dtype=torch.int64)
        splits = cap // 32
        parts = torch.full((batch, heads, splits, dim), float("nan"), device="cuda")
        lse = torch.full((batch, heads, splits), float("nan"), device="cuda")
        flags = torch.ones(batch, cap, dtype=torch.bool, device="cuda")
        flags[1, :7] = False
        flags[3, :] = False
        result = query.new_empty(batch, 1, heads, dim)
        for length in (31, 32, 33, 127, 255, 256, 257, 510, 512, 513, 1025, 33):
            valid = torch.tensor([length], dtype=torch.int32, device="cuda")
            _append[(batch * kv,)](*new, slots, valid, kv, dim, cap, dim)
            for bank, tail in zip(banks, new):
                torch.testing.assert_close(bank[:, :, length - 1:length], tail, atol=0, rtol=0)
            for mode in (0, 1):
                _read[(splits, heads, batch)](query, slots, flags, parts, lse, valid, dim ** -0.5,
                                              heads, kv, dim, cap, mode, dim, True)
                _finish_live[(batch * heads,)](parts, lse, result, valid, dim, splits, dim)
                mask = flags[:, None, None, :length] if mode else None
                ref = attend_one(query, *(b[:, :, :length] for b in banks), mask, dim ** -0.5)
                # The live tile grid and the compact grid may reduce FP32
                # partials in different orders before rounding to BF16.
                torch.testing.assert_close(result, ref, atol=2e-5, rtol=torch.finfo(result.dtype).eps)
                if mode:
                    self.assertEqual(torch.count_nonzero(result[3]).item(), 0)
