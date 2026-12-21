import tempfile
import unittest
from pathlib import Path

import onnx
import torch

from axonmill.compilers.decoder_graph import group_rms, logical_graph, rms
from axonmill.compilers.node_error import load_replay
from axonmill.compilers.standard_onnx import Writer


class Norm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.linspace(.2, 1.8, 64).bfloat16())
        self.head = torch.nn.Parameter(self.scale[:16].detach().clone())

    def forward(self, x):
        return group_rms(rms(x, self.scale, 1e-5), self.head, 1e-6)


class DecoderNorm(unittest.TestCase):
    def test_round_before_scale(self):
        def reference(x, w, eps):
            y = x.reshape(-1, w.numel()).float()
            unit = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
            return (w * unit.bfloat16()).reshape_as(x)

        model = Norm()
        x = torch.randn(37, 64, generator=torch.Generator().manual_seed(123)).bfloat16()
        expected = reference(reference(x, model.scale, 1e-5), model.head, 1e-6)
        self.assertTrue(torch.equal(model(x), expected))

    def test_export_and_replay(self):
        x = torch.ones(4, 64, dtype=torch.bfloat16)
        program = torch.export.export(Norm(), (x,))
        raw = str(program.graph)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.pt2"
            torch.export.save(program, path)
            replay, params = load_replay(path, "cpu")
            Writer(program).save(path.with_suffix(".onnx"))
            graph = onnx.load(path.with_suffix(".onnx"))
        self.assertEqual(str(program.graph), raw)
        self.assertNotIn("muxrt", raw)
        self.assertEqual(len(params), 2)
        calls = [n for n in replay.graph.nodes if n.op == "call_function"]
        self.assertEqual([n.target for n in calls], [rms, group_rms])
        self.assertEqual([n.name for n in calls], ["mul_1", "reshape_as"])
        self.assertEqual(sum(n.op_type == "RMSNormalization" for n in graph.graph.node), 2)

    def test_shared_norm_cannot_be_folded(self):
        class Shared(Norm):
            def forward(self, x):
                y = torch.nn.functional.rms_norm(x, [64], None, 1e-5)
                return self.scale * y + y

        program = torch.export.export(Shared(), (torch.ones(4, 64, dtype=torch.bfloat16),))
        with self.assertRaisesRegex(ValueError, "private edge"):
            logical_graph(program.graph)
