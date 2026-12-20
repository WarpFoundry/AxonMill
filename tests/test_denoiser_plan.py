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

    def test_incompatible_sources(self):
        with self.assertRaisesRegex(ValueError, "worker"):
            compile_plan(self.root, observation=dict(worker_sha256="old"))
        with self.assertRaisesRegex(ValueError, "threshold"):
            compile_plan(self.root, views=True, minimum_bytes=1)
        self.graph["nodes"][0]["implementation"] = "channel_view"
        self.plugin.write_text(json.dumps(dict(denoiser=self.graph)))
        with self.assertRaisesRegex(ValueError, "unoptimized"):
            compile_plan(self.root, views=True)
