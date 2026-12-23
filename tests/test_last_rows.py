from io import BytesIO
import struct
import unittest

import torch
from torch import nn

from axonmill.compilers.last_rows import ROLES, observe, profile, read_prompt


def grant(start, ids, complete):
    return struct.pack(f"<QQQ{len(ids)}I", start, len(ids), complete, *ids)


def tensor(role):
    return struct.pack("<QQQHH", role, 1, 2, 0, 0)


class LastRowsTest(unittest.TestCase):
    def test_two_prompts_and_short_grant(self):
        data = b"".join(tensor(i) for i in ROLES+(13,))
        stream = BytesIO(grant(0, [5, 7], 0)+grant(2, [9], 1)+data+grant(0, [3], 1)+data)
        a = read_prompt(stream, [5, 7, 9], 1, 2)
        b = read_prompt(stream, [3], 1, 2)
        self.assertEqual(a.shape, (6, 2))
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(stream.read(), b"")

    def test_invalid_inputs(self):
        for raw in (b"", grant(0, [], 0), grant(1, [9], 1), grant(0, [9], 0),
                    grant(0, [7], 1), grant(0, [9], 1)+tensor(2),
                    grant(0, [9], 1)+tensor(1)[:-1]):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                read_prompt(BytesIO(raw), [9], 1, 2)

    def test_residual_chain(self):
        x = torch.zeros(11, 2, dtype=torch.bfloat16)
        x[2], x[4], x[5] = 1, 2, 3
        y = x.clone()
        y[3] = 4
        self.assertEqual(profile(x, y)[3].tolist(), [32, 32])
        x[5] = 2
        with self.assertRaisesRegex(ValueError, "residual"):
            profile(x, y)

    def test_nonfinite_and_wrong_embedding(self):
        x = torch.zeros(6, 2, dtype=torch.bfloat16)
        for i, value in ((0, 1), (5, float("inf"))):
            y = x.clone()
            y[i] = value
            with self.assertRaises(ValueError):
                profile(x, y)

    def test_hooks_are_temporary(self):
        body = nn.Module()
        layer = nn.Module()
        body.layers = nn.ModuleList([layer])
        body.norm = nn.Identity()
        layer.input_layernorm = nn.Identity()
        layer.self_attn = nn.Identity()
        layer.post_attention_layernorm = nn.Identity()
        layer.mlp = nn.Identity()
        x = torch.arange(6).view(1, 3, 2)
        with self.assertRaisesRegex(RuntimeError, "abort"), observe(body) as rows:
            layer.input_layernorm(x)
            layer.self_attn(x)
            layer.post_attention_layernorm(x)
            layer.mlp(x)
            body.norm(x)
            raise RuntimeError("abort")
        layer.input_layernorm(x)
        body.norm(x)
        self.assertEqual([r.tolist() for r in rows], [[4, 5]]*6)
