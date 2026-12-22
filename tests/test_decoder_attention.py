import tempfile
import unittest
from pathlib import Path

import torch

from axonmill.compilers.decoder_attention import causal_gqa, rotary
from axonmill.compilers.decoder_graph import logical_graph
from axonmill.compilers.node_error import evaluate, load_replay


class Attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        phase = torch.arange(16).view(4, 4).float().repeat(1, 2)
        self.register_buffer("cos", phase.cos().bfloat16())
        self.register_buffer("sin", phase.sin().bfloat16())

    def forward(self, x):
        y = rotary(x, self.cos, self.sin)
        return causal_gqa(y, y, x, 8)


class DecoderAttention(unittest.TestCase):
    def setUp(self):
        self.x = torch.randn(4, 16, generator=torch.Generator().manual_seed(9)).bfloat16()
        self.model = Attention()
        self.program = torch.export.export(self.model, (self.x,))

    def test_native_torch_and_short_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"model.pt2"
            torch.export.save(self.program, path)
            raw = torch.export.load(path)
            self.assertNotIn("muxrt", str(raw.graph))
            self.assertTrue(torch.equal(raw.module()(self.x), self.model(self.x)))
            replay, inputs = load_replay(path, "cpu")
        calls = []
        for n in replay.graph.nodes:
            if n.op == "placeholder":
                inputs.setdefault(n, self.x[:3])
            if n.op == "call_function":
                calls.append(n)
                inputs[n] = evaluate(n, inputs, 3)
        self.assertEqual([n.target for n in calls], [rotary, causal_gqa])
        self.assertTrue(torch.equal(inputs[calls[-1]], self.model(self.x)[:3]))

    def test_reject_changed_causality_and_rotation(self):
        for op in (torch.ops.aten.triu.default, torch.ops.aten.chunk.default):
            node = next(n for n in self.program.graph.nodes if n.target == op)
            original = node.args
            node.args = (*original[:-1], 0)
            with self.assertRaisesRegex(ValueError, "expected"):
                logical_graph(self.program.graph)
            node.args = original


class StandardSDPA(unittest.TestCase):
    def test_grouped_interleaved_projections(self):
        from axonmill.compilers.decoder_attention import causal_sdpa

        class Grouped(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.kv = torch.nn.Linear(16, 8, bias=False)

            def forward(self, x):
                q = x.view(len(x), 2, 8).transpose(0, 1)
                kv = self.kv(x).view(len(x), -1, 8).transpose(0, 1)
                y = torch.nn.functional.scaled_dot_product_attention(q, kv, kv, is_causal=True, enable_gqa=True)
                return y.transpose(0, 1).reshape_as(x)

        x = torch.randn(4, 16).bfloat16()
        model = Grouped().bfloat16()
        program = torch.export.export(model, (x,))
        original = str(program.graph)
        folded = logical_graph(program.graph)
        self.assertEqual(original, str(program.graph))
        self.assertEqual([n.target for n in folded.nodes if n.op == "call_function"],
                         [torch.ops.aten.linear.default, causal_sdpa])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"model.pt2"
            torch.export.save(program, path)
            replay, inputs = load_replay(path, "cpu")
            for n in replay.graph.nodes:
                if n.op == "placeholder":
                    inputs.setdefault(n, x[:3])
                elif n.op == "call_function":
                    result = inputs[n] = evaluate(n, inputs, 3)
            self.assertTrue(torch.equal(result, model(x[:3])))
        dot = next(n for n in program.graph.nodes if n.target == torch.ops.aten.scaled_dot_product_attention.default)
        for kwargs in (dict(enable_gqa=False), dict(enable_gqa=True, scale=1.0)):
            dot.kwargs = kwargs
            with self.assertRaisesRegex(ValueError, "SDPA"):
                logical_graph(program.graph)

    def test_shared_heads_survive_until_the_last_valid_reader(self):
        from axonmill.compilers.decoder_attention import causal_sdpa

        class Readers(torch.nn.Module):
            def forward(self, x):
                h = x.view(4, -1, 4).transpose(0, 1)
                a = torch.nn.functional.scaled_dot_product_attention(h, h, h, is_causal=True)
                hidden = a.transpose(0, 1).reshape_as(x)
                if mode == "mixed":
                    return hidden + h.transpose(0, 1).reshape_as(x)
                q = hidden.view(4, -1, 4).transpose(0, 1)
                b = torch.nn.functional.scaled_dot_product_attention(q, h, h, is_causal=mode == "valid")
                return b.transpose(0, 1).reshape_as(hidden)

        x = torch.randn(4, 16).bfloat16()
        for mode in ("valid", "mixed", "noncausal"):
            program = torch.export.export(Readers(), (x,))
            original = str(program.graph)
            if mode == "valid":
                graph = logical_graph(program.graph)
                calls = [n for n in graph.nodes if n.op == "call_function"]
                self.assertEqual([n.target for n in calls], [causal_sdpa]*2)
                self.assertEqual(calls[1].args[:3], (calls[0], *calls[0].args[1:3]))
                output, = torch.fx.GraphModule({}, graph)(x)
                self.assertTrue(torch.equal(output, Readers()(x)))
            else:
                with self.assertRaisesRegex(ValueError, "SDPA"):
                    logical_graph(program.graph)
            self.assertEqual(str(program.graph), original)
