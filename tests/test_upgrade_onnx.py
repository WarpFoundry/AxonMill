from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
from onnx import helper as h, numpy_helper, TensorProto as T

from axonmill.compilers.upgrade_onnx import upgrade


def body(version, op="Mul"):
    return h.make_function("demo", "Square", ["a"], ["b"], [
        h.make_node(op, ["a", "a"], ["tmp"]),
        h.make_node("Relu", ["tmp"], ["b"])], [h.make_opsetid("", version)])


def provider(add):
    add.onnx("demo", "Square", 1, np.square, body)


def fixture(folder):
    inputs = [h.make_tensor_value_info(name, T.BFLOAT16, [2, 4]) for name in ("x", "y")]
    dtype = h.tensor_dtype_to_np_dtype(T.BFLOAT16)
    weight = numpy_helper.from_array(np.arange(1, 9).reshape(2, 4).astype(dtype), "weight")
    graph = h.make_graph([h.make_node("Square", ["x"], ["tmp"], domain="demo"),
                          h.make_node("Square", ["tmp"], ["out"], domain="demo"),
                          h.make_node("Mul", ["out", "weight"], ["y"])],
                         "example", inputs[:1], inputs[1:], [weight])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17), h.make_opsetid("demo", 1)])
    onnx.save(model, folder/"input.onnx")
    for i, start in enumerate([0, -4]):
        sample = folder/str(i)
        sample.mkdir()
        x = np.arange(start, start+8).reshape(2, 4).astype(dtype)
        onnx.save_tensor(numpy_helper.from_array(x), sample/"input_0.pb")


class Migration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        fixture(self.root)
        self.src, self.dest = self.root/"input.onnx", self.root/"output.onnx"

    def convert(self, *providers):
        return upgrade(self.src, self.dest, providers=providers, examples=[self.root/"0", self.root/"1"])

    def test_names_and_examples(self):
        report = self.convert(provider)
        self.assertEqual(report["replaced"], {"demo::Square@1": 2})
        self.assertEqual(report["examples"], 2)
        model = onnx.load(self.dest)
        self.assertEqual([n.op_type for n in model.graph.node], ["Mul", "Relu"]*2 + ["Mul"])
        self.assertEqual([v.domain for v in model.opset_import], [""])
        with self.assertRaises(FileExistsError):
            self.convert(provider)

    def test_downstream_zero_cannot_hide_incorrect_decomposition(self):
        model = onnx.load(self.src)
        model.graph.initializer[0].raw_data = bytes(16)
        onnx.save(model, self.src)

        def incorrect(add):
            add.onnx("demo", "Square", 1, np.square, lambda v: body(v, "Add"))

        with self.assertRaisesRegex(AssertionError, "mismatch at tmp"):
            self.convert(incorrect)
        self.assertFalse(self.dest.exists())

    def test_rejections(self):
        def wrong_version(add):
            add.onnx("demo", "Square", 2, np.square, body)

        def incorrect(add):
            add.onnx("demo", "Square", 1, np.square, lambda v: body(v, "Add"))

        def wrong_opset(add):
            add.onnx("demo", "Square", 1, np.square, lambda v: body(v+1))

        with self.assertRaisesRegex(ValueError, "unsupported"):
            self.convert(wrong_version)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.convert(provider, provider)
        with self.assertRaisesRegex(ValueError, "invalid standard"):
            self.convert(wrong_opset)
        with self.assertRaises(AssertionError):
            self.convert(incorrect)
        with self.assertRaisesRegex(ValueError, "at least one"):
            upgrade(self.src, self.dest, providers=[provider], examples=[])
        onnx.save_tensor(numpy_helper.from_array(np.zeros((2, 4))), self.root/"1/input_0.pb")
        with self.assertRaisesRegex(ValueError, "shape or dtype"):
            self.convert(provider)
        self.assertFalse(self.dest.exists())
