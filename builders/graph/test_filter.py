"""Both frontends must prove the same temporal direction and channel layout."""
import tempfile
import unittest
from pathlib import Path

import torch
import onnx
from onnx import TensorProto as T, helper as h

from .frontends import torch_graph, onnx_graph


class Filter(torch.nn.Module):
    def __init__(self, start=0):
        super().__init__()
        self.start = start
        self.register_buffer("kernel", torch.arange(20).reshape(5, 1, 4).bfloat16())

    def forward(self, x):
        y = torch.nn.functional.conv1d(x.T, self.kernel, padding=3, groups=5)
        return y[:, self.start:self.start+x.shape[0]].T


def export_onnx(path, **changes):
    attrs = dict(group=5, pads=[3, 0])
    attrs.update(changes)
    def matrix(name):
        return h.make_tensor_value_info(name, T.BFLOAT16, [17, 5])
    nodes = [
        h.make_node("Constant", [], ["axis"], value=h.make_tensor("a", T.INT64, [1], [0])),
        h.make_node("Unsqueeze", ["x", "axis"], ["b"]),
        h.make_node("Transpose", ["b"], ["c"], perm=[0, 2, 1]),
        h.make_node("Conv", ["c", "w"], ["d"], **attrs),
        h.make_node("Transpose", ["d"], ["e"], perm=[0, 2, 1]),
        h.make_node("Squeeze", ["e", "axis"], ["y"]),
    ]
    taps = h.make_tensor("w", T.BFLOAT16, [5, 1, 4], list(range(20)))
    graph = h.make_graph(nodes, "filter", [matrix("x")], [matrix("y")], [taps])
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 23)]), path)


class FilterTest(unittest.TestCase):
    def test_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            pt = Path(tmp)/"filter.pt2"
            other = Path(tmp)/"filter.onnx"
            x = torch.ones(17, 5, dtype=torch.bfloat16)
            torch.export.save(torch.export.export(Filter(), (x,)), pt)
            export_onnx(other)
            left, right = torch_graph(pt), onnx_graph(other)
            self.assertEqual([n["op"] for n in left.nodes], ["input", "causal_filter"])
            self.assertEqual(left.logical_graph(), right.logical_graph())
            self.assertEqual(left.identity(), right.identity())
            packed = Filter().kernel[:, 0].T.contiguous().view(torch.uint16).numpy().tobytes()
            self.assertEqual(b"".join(left._chunks()), packed)
            torch.export.save(torch.export.export(Filter(1), (x,)), pt)
            with self.assertRaisesRegex(ValueError, "causal prefix"):
                torch_graph(pt)
            for bad in (dict(pads=[0, 3]), dict(group=1), dict(strides=[2]), dict(dilations=[2])):
                export_onnx(other, **bad)
                with self.assertRaises(ValueError):
                    onnx_graph(other)
