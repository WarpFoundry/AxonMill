import hashlib
import json
import unittest

from axonmill.compilers.implicit_conv import rewrite


class ImplicitConvTest(unittest.TestCase):
    def setUp(self):
        graph = dict(version=1, nodes=[dict(op="project", kernel=3, channels=64, inputs=[0])])
        self.data = json.dumps(dict(denoiser=graph)).encode()
        nodes = [dict(id="a", op="latent.a", inputs=[]),
                 dict(id="b", op="unfold.b", inputs=["a"]),
                 dict(id="c", op="gemm.c", inputs=["b", "a"])]
        outputs = [dict(id="a", logical=0, bytes=192, shape=[3, 4, 4]),
                   dict(id="b", logical=2, bytes=1728, shape=[27, 4, 4]),
                   dict(id="c", logical=2, bytes=4096, shape=[64, 4, 4])]
        self.report = dict(descriptor_sha256=hashlib.sha256(self.data).hexdigest(),
                           nodes=nodes, outputs=outputs)

    def test_rewrite_only_implementation(self):
        result, stats = rewrite(self.data, self.report, 1728)
        self.assertEqual(stats["removed_payload_bytes"], 1728)
        self.assertEqual(result["denoiser"]["nodes"][0].pop("implementation"), "implicit_3x3")
        self.assertEqual(result, json.loads(self.data))
        with self.assertRaisesRegex(ValueError, "no eligible"):
            rewrite(self.data, self.report, 1729)

    def test_descriptor_binding_and_shape(self):
        with self.assertRaisesRegex(ValueError, "match descriptor"):
            rewrite(self.data+b" ", self.report, 0)
        for key, value in (("bytes", 1724), ("logical", 3), ("shape", [27, 4, 8])):
            out = self.report["outputs"][1]
            old, out[key] = out[key], value
            with self.subTest(key=key), self.assertRaises(ValueError):
                rewrite(self.data, self.report, 0)
            out[key] = old

    def test_shared_or_wrong_operand(self):
        for inputs in (["b", "b"], ["a", "b"]):
            self.report["nodes"][2]["inputs"] = inputs
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                rewrite(self.data, self.report, 0)
