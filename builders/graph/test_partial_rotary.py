from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import onnx
from onnx.reference import ReferenceEvaluator
import torch

from axonmill.compilers.forward_graph import rotate_inputs
from .check_rotary import Rotation, sources
from .frontends import onnx_graph


class TestPartialRotation(TestCase):
    def test_dual_import(self):
        for width, span in ((8, 4), (8, 6), (8, 8), (16, 4)):
            with self.subTest(width=width, span=span), TemporaryDirectory() as tmp:
                model = Rotation(width, span)
                ids = torch.arange(49) % 16
                self.assertTrue(torch.equal(model(ids), model.reference(ids)))
                pt, on = sources(model, Path(tmp))
                oracle = ReferenceEvaluator(str(Path(tmp)/"decoder.onnx"))
                out, = oracle.run(None, {"ids": ids.numpy()})
                self.assertTrue(torch.equal(torch.from_numpy(out.astype("float32")), model.reference(ids).float()))
                self.assertEqual(pt.identity(), on.identity())
                node = pt.nodes[-1]
                self.assertEqual(node["op"], "partial_rotary" if span < width else "rotary")
                self.assertEqual(node.get("width", span), width)

    def test_table_mismatch(self):
        with TemporaryDirectory() as tmp:
            sources(Rotation(), Path(tmp))
            path = Path(tmp)/"decoder.onnx"
            model = onnx.load(path)
            node = next(n for n in model.graph.node if n.op_type == "RotaryEmbedding")
            attr = next(a for a in node.attribute if a.name == "rotary_embedding_dim")
            for invalid in (-2, 0, 3, 6, 10):
                attr.i = invalid
                onnx.save(model, path)
                with self.assertRaisesRegex(ValueError, "rotary heads"):
                    onnx_graph(path)

    def test_capture_checks_tail_provenance(self):
        class Split(torch.nn.Module):
            def forward(self, x, y, cos, sin):
                prefix = x[..., :4]
                other = torch.cat((-prefix[..., 2:], prefix[..., :2]), -1)
                return torch.cat((prefix * cos + other * sin, y[..., 4:]), -1)

        x = torch.randn(1, 2, 5, 8).bfloat16()
        c = torch.randn(1, 1, 5, 4).bfloat16()
        prog = torch.export.export(Split(), (x, x.clone(), c, c.clone()))
        nodes = list(prog.graph.nodes)
        out = nodes[-1].args[0][0]
        with self.assertRaisesRegex(ValueError, "partition"):
            rotate_inputs(out, 8)
        tail = out.args[0][1]
        tail.args = (nodes[0], *tail.args[1:])
        self.assertEqual(rotate_inputs(out, 8), (nodes[0], nodes[2], nodes[3]))

    def test_static_alias_writes(self):
        from axonmill.compilers.forward_graph import static_values

        class Tables(torch.nn.Module):
            def __init__(self, mode):
                super().__init__()
                self.mode = mode

            def forward(self, dynamic):
                rows = torch.arange(4).view(1, 4).expand(2, -1).float()
                target = rows[0]
                source = rows[1]
                if self.mode == "dynamic":
                    source = dynamic
                elif self.mode == "signed_zero":
                    source = -source
                target[:1].copy_(source[:1])
                return target.cos()

        for mode in ("same", "signed_zero", "dynamic"):
            model = Tables(mode)
            data = torch.zeros(4)
            prog = torch.export.export(model, (data,))
            if mode == "same":
                node = next(n for n in prog.graph.nodes if n.target == torch.ops.aten.cos.default)
                self.assertTrue(torch.equal(static_values(prog)[node], model(data)))
            else:
                with self.assertRaisesRegex(ValueError, "write to static"):
                    static_values(prog)
