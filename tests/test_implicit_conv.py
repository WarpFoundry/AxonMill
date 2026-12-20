from copy import deepcopy
import unittest

from axonmill.compilers.implicit_conv import candidates


class ImplicitConvTest(unittest.TestCase):
    def setUp(self):
        graph = dict(version=1, nodes=[dict(op="project", kernel=3, channels=64, inputs=[0])])
        self.graph = graph
        nodes = [dict(id="a", op="latent.a", inputs=[]),
                 dict(id="b", op="unfold.b", inputs=["a"]),
                 dict(id="c", op="gemm.c", inputs=["b", "a"])]
        outputs = [dict(id="a", logical=0, bytes=192, shape=[3, 4, 4]),
                   dict(id="b", logical=2, bytes=1728, shape=[27, 4, 4]),
                   dict(id="c", logical=2, bytes=4096, shape=[64, 4, 4])]
        self.report = dict(nodes=nodes, outputs=outputs)

    def test_read_only_candidates(self):
        original = deepcopy(self.graph)
        self.assertEqual(candidates(self.graph, self.report, 1728), {2: 1728})
        self.assertEqual(self.graph, original)
        with self.assertRaisesRegex(ValueError, "no eligible"):
            candidates(self.graph, self.report, 1729)

    def test_shape(self):
        for key, value in (("bytes", 1724), ("logical", 3), ("shape", [27, 4, 8])):
            out = self.report["outputs"][1]
            old, out[key] = out[key], value
            with self.subTest(key=key), self.assertRaises(ValueError):
                candidates(self.graph, self.report, 0)
            out[key] = old

    def test_shared_or_wrong_operand(self):
        for inputs in (["b", "b"], ["a", "b"]):
            self.report["nodes"][2]["inputs"] = inputs
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                candidates(self.graph, self.report, 0)
