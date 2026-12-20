import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from axonmill.compilers.denoiser_plan import compile_plan


class DenoiserPlanTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        package = self.root/"package"
        package.mkdir()
        self.graph = dict(version=1, nodes=[dict(op="concat", inputs=[0, 1]), dict(op="norm", inputs=[2])])
        self.plugin = package/"plugin.json"
        self.plugin.write_text(json.dumps(dict(denoiser=self.graph, tasks=["diffuse"])))
        (package/"diffusion_pytorch_model.safetensors").write_bytes(b"data")
        (package/"worker").write_bytes(b"never execute this")

    def test_bound_choices_only(self):
        plan = compile_plan(self.root, views=True)
        self.assertEqual(plan["choices"], [dict(node=2, implementation="channel_view")])
        canonical = json.dumps(self.graph, sort_keys=True, separators=(",", ":")).encode()
        self.assertEqual(plan["graph_sha256"], hashlib.sha256(canonical).hexdigest())
        self.assertEqual(plan["weights_sha256"], hashlib.sha256(b"data").hexdigest())
        self.assertEqual(set(plan), {"schema", "graph_sha256", "weights_sha256", "choices"})
        self.assertEqual(json.loads(self.plugin.read_text())["denoiser"], self.graph)

    def test_nearest_view_requires_compatible_readers(self):
        self.graph["nodes"].extend([
            dict(op="nearest", inputs=[3]),
            dict(op="project", inputs=[4], kernel=3, stride=1),
            dict(op="project", inputs=[4, 5], kernel=3, stride=1)])
        self.plugin.write_text(json.dumps(dict(denoiser=self.graph)))
        plan = compile_plan(self.root, views=True, nearest=True)
        self.assertEqual(plan["choices"], [dict(node=2, implementation="channel_view"),
                                           dict(node=4, implementation="nearest_view")])
        for patch in (dict(stride=2), dict(stride=True), dict(kernel=1), dict(inputs=[5, 4]),
                      dict(op="norm"), dict(inputs=[4, 4])):
            nodes = self.graph["nodes"]
            graph = dict(self.graph, nodes=[*nodes[:-1], dict(nodes[-1], **patch)])
            self.plugin.write_text(json.dumps(dict(denoiser=graph)))
            with self.subTest(patch=patch), self.assertRaisesRegex(ValueError, "no eligible nearest"):
                compile_plan(self.root, nearest=True)
        with self.assertRaisesRegex(ValueError, "matching"):
            compile_plan(self.root, scratch=True, nearest=True, observation={})

    def test_combined_plan_preserves_node_order(self):
        self.graph["nodes"].append(dict(op="project", inputs=[3], kernel=3, channels=64))
        source = json.dumps(dict(denoiser=self.graph)).encode()
        self.plugin.write_bytes(source)
        trace = dict(worker_sha256=hashlib.sha256(b"never execute this").hexdigest(),
                     descriptor_sha256=hashlib.sha256(source).hexdigest(),
                     nodes=[dict(id="a", op="norm.a", inputs=[]),
                            dict(id="b", op="unfold.b", inputs=["a"]),
                            dict(id="c", op="gemm.c", inputs=["b"])],
                     outputs=[dict(id="a", logical=3, bytes=192, shape=[3, 4, 4]),
                              dict(id="b", logical=4, bytes=1728, shape=[27, 4, 4]),
                              dict(id="c", logical=4, bytes=4096, shape=[64, 4, 4])])
        plan = compile_plan(self.root, views=True, observation=trace)
        self.assertEqual(plan["choices"], [dict(node=2, implementation="channel_view"),
                                           dict(node=4, implementation="implicit_3x3")])
        self.assertEqual(self.plugin.read_bytes(), source)

    def test_scratch_preserves_measured_choices_and_original_identity(self):
        base = compile_plan(self.root, views=True)
        self.graph["nodes"][0]["implementation"] = "channel_view"
        self.plugin.write_text(json.dumps(dict(denoiser=self.graph)))
        trace = dict(worker_sha256=hashlib.sha256(b"never execute this").hexdigest(),
                     descriptor_sha256=hashlib.sha256(self.plugin.read_bytes()).hexdigest(),
                     nodes=[dict(id=k, op=k, inputs=list(args)) for k, args in
                            zip("abcd", ("", "aa", "b", "c"), strict=True)],
                     outputs=[dict(id=k, bytes=256) for k in "abcd"])
        result = compile_plan(self.root, observation=trace, scratch=True)
        self.assertEqual(result, dict(base, schema="denoiser-scratch-v1", scratch_slots=[0, 1, 0]))
        with self.assertRaisesRegex(ValueError, "matching"):
            compile_plan(self.root, observation=trace, scratch=True, views=True)

    def test_incompatible_sources(self):
        with self.assertRaisesRegex(ValueError, "worker"):
            compile_plan(self.root, observation=dict(worker_sha256="old"))
        with self.assertRaisesRegex(ValueError, "match descriptor"):
            compile_plan(self.root, observation=dict(
                worker_sha256=hashlib.sha256(b"never execute this").hexdigest(), descriptor_sha256="old"))
        with self.assertRaisesRegex(ValueError, "threshold"):
            compile_plan(self.root, views=True, minimum_bytes=1)
        self.graph["nodes"][0]["implementation"] = "channel_view"
        self.plugin.write_text(json.dumps(dict(denoiser=self.graph)))
        with self.assertRaisesRegex(ValueError, "unoptimized"):
            compile_plan(self.root, views=True)
