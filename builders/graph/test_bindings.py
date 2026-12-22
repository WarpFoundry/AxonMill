"""Direct calls must be explicitly bound and cannot impersonate standard ops."""
import hashlib
from pathlib import Path
import tempfile
import unittest

import onnx
from onnx import helper as h, TensorProto as T

from .bindings import Bindings
from .frontends import onnx_graph


class DirectBindings(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"demo.onnx"
        self.rule = dict(domain="example", name="Relu", version=2, arguments=["x"],
                         contract="pure-bf16-same-shape", operation="test.external")
        self.source()

    def source(self, shape=(4, 8), **attrs):
        x = h.make_tensor_value_info("x", T.BFLOAT16, [4, 8])
        y = h.make_tensor_value_info("y", T.BFLOAT16, shape)
        node = h.make_node("Relu", ["x"], ["y"], domain="example", **attrs)
        graph = h.make_graph([node], "direct", [x], [y])
        onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 17), h.make_opsetid("example", 2)]),
                  self.path)
        self.plan = dict(schema="matrix-bindings-v1", source_sha256=hashlib.sha256(self.path.read_bytes()).hexdigest(),
                         library_sha256="a"*64, calls=[self.rule])

    def read(self):
        bindings = Bindings(self.path, self.plan)
        graph = onnx_graph(self.path, bindings=bindings)
        bindings.check_live(graph)
        return graph.nodes[-1]

    def test_no_implicit_lowering(self):
        with self.assertRaises(ValueError):
            onnx_graph(self.path)
        self.assertEqual(self.read(), dict(op="native", args=["n0"], shape=[4, 8], operation="test.external"))
        self.plan["source_sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "identity"):
            self.read()

    def test_contract(self):
        for change in [dict(version=1), dict(domain=""), dict(name="Missing"), dict(arguments=[]),
                       dict(arguments=["x", "y"]), dict(contract="stateful")]:
            self.plan["calls"] = [dict(self.rule, **change)]
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.read()
        self.plan["calls"] = [self.rule]*2
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.read()

    def test_attributes_and_shapes(self):
        self.source(alpha=1)
        with self.assertRaisesRegex(ValueError, "unsupported native"):
            self.read()
        self.source((8, 4))
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            self.read()
