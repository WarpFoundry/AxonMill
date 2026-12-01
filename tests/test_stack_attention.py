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

    def test_fused_rotary_and_cache_use_the_model_rounding_boundaries(self):
        import torch
        from axonmill.runtime.norm import _rms
        from axonmill.runtime.stack_graph import _prepare_qkv

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        rng = torch.Generator(device="cuda").manual_seed(35)
        heads, kv, dim, capacity = 8, 2, 256, 17

        def sample(*shape):
            return torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=rng)

        for batch in (1, 4):
            packed = sample(batch, (2 * heads + 2 * kv) * dim)
            raw, keys, values = packed.split((2 * heads * dim, kv * dim, kv * dim), -1)
            query = raw.view(batch, heads, 2 * dim)[..., :dim]
            keys = keys.view(batch, kv, dim)
            values = values.view_as(keys)
            gains = [sample(dim).float() for _ in range(2)]
            for rotary in (64, 256):
                cos, sin = (sample(batch, 1, rotary) for _ in range(2))
                before = []
                for tensor, gain in zip((query, keys), gains):
                    norm = torch.empty_like(tensor.contiguous())
                    _rms[(tensor.numel() // dim,)](tensor.contiguous(), gain, norm, dim, 1e-6,
                                                    dim, enable_fp_fusion=False)
                    prefix, rest = norm.split([rotary, dim - rotary], -1)
                    left, right = prefix.chunk(2, -1)
                    rotated = prefix * cos + torch.cat((-right, left), -1) * sin
                    before.append(torch.cat((rotated, rest), -1))
                banks = [sample(batch, kv, capacity, dim) for _ in range(2)]
                expected = [bank.clone() for bank in banks]
                slots = torch.tensor([bank.data_ptr() for bank in banks], device="cuda")
                result = torch.empty_like(before[0])
                for length in (1, 9, capacity):
                    _prepare_qkv[(heads + kv, batch)](
                        packed, *gains, cos, sin, result, slots, torch.tensor([length], device="cuda"),
                        heads, kv, dim, rotary, capacity, 1e-6, 1e-6, dim, enable_fp_fusion=False)
                    expected[0][:, :, length - 1].copy_(before[1])
                    expected[1][:, :, length - 1].copy_(values)
                    for actual, reference in zip((result, *banks), (before[0], *expected)):
                        self.assertTrue(torch.equal(actual, reference))
