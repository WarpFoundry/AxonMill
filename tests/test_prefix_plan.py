import json
from pathlib import Path
import tempfile
import unittest

from axonmill.compilers.prefix import compile_plan


class PrefixPlanTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        package = self.root / "package"
        package.mkdir()
        self.weights = package / "weights.bin"
        self.weights.write_bytes(bytes.fromhex("0000 80ff 0000 0000"))
        nodes = [("input", []), ("transpose", ["n0"]), ("matmul", ["n0", "n1"]),
                 ("add", ["w0", "n2"]), ("softmax", ["n3"]), ("matmul", ["n4", "n0"])]
        self.ir = dict(version=1, dtype="bf16", constants={"w0": dict(shape=[2, 2], offset=0)},
                       nodes=[dict(op=op, args=args, shape=[2, 2]) for op, args in nodes])

    def plan(self, forced=False):
        manifest = dict(abi=1, targets=dict(cuda=dict(worker_options=dict(graph=self.ir))))
        (self.root / "package/muxrt_model.json").write_text(json.dumps(manifest))
        return compile_plan(self.root, forced)

    def test_causal_and_forced_replay(self):
        plan = self.plan()
        self.assertEqual(plan["history"], ["n0", "n1", "n5"])
        self.assertIsNone(plan["fallback"])
        forced = self.plan(True)
        self.assertEqual(forced["history"], [])
        self.assertEqual(plan["graph_sha256"], forced["graph_sha256"])

    def test_weight_change_invalidates_proof(self):
        before = self.plan()
        self.weights.write_bytes(bytes(8))
        after = self.plan()
        self.assertNotEqual(before["weights_sha256"], after["weights_sha256"])
        self.assertTrue(after["fallback"])
        self.assertEqual(after["history"], [])

    def test_invalid_input(self):
        self.weights.write_bytes(bytes(6))
        with self.assertRaisesRegex(ValueError, "extent"):
            self.plan()
        self.ir["prefix"] = {}
        with self.assertRaisesRegex(ValueError, "unoptimized"):
            self.plan()

    def test_missing_rule(self):
        self.ir["nodes"][-1]["op"] = "unsupported"
        with self.assertRaisesRegex(ValueError, "n5"):
            self.plan()
