"""Data-only validation before the installed denoiser worker inspects an implementation."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from .denoiser import apply_plan


class DenoiserPlanTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.checkpoint = Path(work.name)
        (self.checkpoint/"diffusion_pytorch_model.safetensors").write_bytes(b"weights")
        self.graph = dict(version=1, nodes=[dict(op="concat", inputs=[0, 1])])
        canonical = json.dumps(self.graph, sort_keys=True, separators=(",", ":")).encode()
        self.choice = dict(node=2, implementation="channel_view")
        self.plan = dict(schema="denoiser-implementations-v1", choices=[self.choice],
                         graph_sha256=hashlib.sha256(canonical).hexdigest(),
                         weights_sha256=hashlib.sha256(b"weights").hexdigest())

    def test_scratch_plan(self):
        plan = dict(self.plan, schema="denoiser-scratch-v1", scratch_slots=[0, 1, 0])
        plan["choices"] = []
        graph = deepcopy(self.graph)
        apply_plan(graph, self.checkpoint, plan)
        self.assertEqual(graph, dict(self.graph, scratch_slots=[0, 1, 0]))
        for patch in (dict(choices=None), dict(scratch_slots=[True]), dict(scratch_slots=[0, 2]),
                      dict(scratch_slots=[]), dict(weights_sha256="changed")):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                apply_plan(deepcopy(self.graph), self.checkpoint, dict(plan, **patch))

    def test_invalid_last_choice_preserves_graph(self):
        before = deepcopy(self.graph)
        plan = dict(self.plan, schema="denoiser-scratch-v1", scratch_slots=[0],
                    choices=[self.choice, self.choice])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            apply_plan(self.graph, self.checkpoint, plan)
        self.assertEqual(self.graph, before)
        apply_plan(self.graph, self.checkpoint, self.plan)
        self.assertNotIn("scratch_slots", self.graph)

    def test_preserve_dependencies(self):
        result = deepcopy(self.graph)
        apply_plan(result, self.checkpoint, self.plan)
        self.assertEqual(result["nodes"][0].pop("implementation"), "channel_view")
        self.assertEqual(result, self.graph)

    def test_reject_substitution(self):
        for patch in [dict(graph_sha256="other"), dict(weights_sha256="other"), dict(worker="other"),
                      dict(choices=[]), dict(choices=[self.choice]*2),
                      dict(choices=[dict(self.choice, inputs=[1, 0])]),
                      dict(choices=[dict(self.choice, node=3)])]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                apply_plan(deepcopy(self.graph), self.checkpoint, {**self.plan, **patch})
