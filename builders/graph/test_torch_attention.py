"""Verify canonical exported attention without importing a model adapter."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch

from .frontends import torch_graph


class Attention(torch.nn.Module):
    def __init__(self, fault=None):
        super().__init__()
        self.fault = fault
        self.register_buffer("cos", torch.ones(4, 8, dtype=torch.bfloat16))
        self.register_buffer("sin", torch.zeros(4, 8, dtype=torch.bfloat16))
        self.register_buffer("w", torch.ones(8, 16, dtype=torch.bfloat16))

    def forward(self, x):
        h = x.view(4, -1, 8)
        a, b = h.chunk(2, -1)
        direct = h * self.cos.unsqueeze(1)
        other = torch.cat((-a, b) if self.fault == "direction" else (-b, a), -1)
        query = (direct + other * self.sin.unsqueeze(1)).reshape_as(x)
        kv = torch.nn.functional.linear(x, self.w)
        keys = kv.view(4, -1, 8).transpose(0, 1).repeat_interleave(2, dim=0)
        values = kv.view(4, -1, 8).transpose(0, 1).repeat_interleave(2, dim=0)
        q = query.view(4, -1, 8).transpose(0, 1)
        scores = (q @ keys.transpose(1, 2)) * (1. if self.fault == "scale" else 8**-.5)
        mask = torch.ops.aten.full_like.default(scores, -torch.inf).triu(0 if self.fault == "mask" else 1)
        logits = torch.ops.aten._to_copy.default(scores + mask, dtype=torch.float32)
        probs = torch.softmax(logits, -1)
        weights = torch.ops.aten._to_copy.default(probs, dtype=torch.bfloat16)
        out = (weights @ values).transpose(0, 1).reshape_as(query)
        return out + direct.reshape_as(x) if self.fault == "shared" else out


class TorchAttention(TestCase):
    def capture(self, fault=None):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"decoder.pt2"
            x = torch.ones(4, 16, dtype=torch.bfloat16)
            torch.export.save(torch.export.export(Attention(fault), (x,)), path)
            return torch_graph(path)

    def test_split_rotation_and_grouped_keys(self):
        graph = self.capture()
        self.assertEqual([n["op"] for n in graph.nodes], ["input", "rotary", "linear", "causal_gqa"])
        self.assertEqual(graph.nodes[-1]["width"], 8)
        self.assertEqual(graph.sources["n3"], "reshape_as_1")

    def test_reject_unsafe_folds(self):
        for fault in ("direction", "scale", "mask", "shared"):
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, "expected aten|shared attention"):
                self.capture(fault)


class StandardSDPA(TestCase):
    def capture(self, **options):
        class Block(torch.nn.Module):
            def forward(self, x):
                # The same private projection can fill multiple SDPA roles.
                h = x.view(4, -1, 4).transpose(0, 1)
                mask = h if options.get("masked") else None
                kwargs = {} if mask is not None else options
                out = torch.nn.functional.scaled_dot_product_attention(h, h, h, attn_mask=mask, **kwargs)
                return out.transpose(0, 1).reshape_as(x)

        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"attention.pt2"
            torch.export.save(torch.export.export(Block(), (torch.ones(4, 16, dtype=torch.bfloat16),)), path)
            return torch_graph(path)

    def test_multi_head(self):
        graph = self.capture(is_causal=True)
        self.assertEqual([n["op"] for n in graph.nodes], ["input", "causal_sdpa"])
        self.assertEqual(graph.nodes[-1]["args"], ["n0"]*3)
        self.assertEqual(graph.nodes[-1]["width"], 4)

    def test_reject_changed_semantics(self):
        for opts in ({}, dict(masked=True), dict(is_causal=True, scale=0.25), dict(is_causal=True, dropout_p=0.1)):
            with self.subTest(opts=opts), self.assertRaisesRegex(ValueError, "causal SDPA"):
                self.capture(**opts)

    def test_shared_heads_require_only_causal_attention_readers(self):
        class Readers(torch.nn.Module):
            def forward(self, x):
                h = x.view(4, -1, 4).transpose(0, 1)
                y = torch.nn.functional.scaled_dot_product_attention(h, h, h, is_causal=True)
                a = y.transpose(0, 1).reshape_as(x)
                if mode == "mixed":
                    return a + h.transpose(0, 1).reshape_as(x)
                q = a.view(4, -1, 4).transpose(0, 1)
                b = torch.nn.functional.scaled_dot_product_attention(q, h, h, is_causal=mode == "valid")
                return b.transpose(0, 1).reshape_as(a)

        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"shared.pt2"
            for mode in ("mixed", "noncausal", "valid"):
                torch.export.save(torch.export.export(Readers(), (torch.ones(4, 16, dtype=torch.bfloat16),)), path)
                if mode == "valid":
                    graph = torch_graph(path)
                    self.assertEqual([n["args"] for n in graph.nodes[1:]],
                                     [["n0"]*3, ["n1", "n0", "n0"]])
                else:
                    with self.assertRaisesRegex(ValueError, "non-SDPA reader|causal SDPA"):
                        torch_graph(path)
