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
