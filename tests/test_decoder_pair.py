import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from axonmill.compilers import decoder_pair
from axonmill.compilers.artifacts import sha


class DecoderPairTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        for name in ("host", "planner", "graph.pt2", "graph.onnx"):
            (root/name).write_text(name)
        self.dest = root/"output"

    def build(self, fault=None):
        def stage(folder, fmt):
            package = folder/"package"
            package.mkdir(parents=True)
            for name in ("worker", "muxrt_model.json", "weights.bin"):
                (package/name).write_text(name)
            (folder/"mapping.json").write_text(fmt)
            (folder/"deploy.json").write_text("{}")

        def plan(host, source, folder, **opts):
            self.assertEqual(source, self.root/"graph.pt2")
            stage(folder, "pt2")
            data = dict(generation="greedy", weights_sha256=sha(folder/"package/weights.bin"))
            (folder/"prefix-plan.json").write_text(json.dumps(data))

        def peer(command, check):
            self.assertTrue(check)
            self.assertEqual(command[3], self.root/"graph.onnx")
            self.assertEqual(command[-4:], ["--batch-size", "2", "--max-sessions", "4"])
            self.assertTrue(Path(command[6]).is_file())
            stage(command[4], "onnx")
            if fault:
                fault(command[4])

        with patch.object(decoder_pair.prefix, "build_deployment", side_effect=plan) as build, \
                patch.object(decoder_pair.prefix, "verify_import") as verify, \
                patch.object(decoder_pair.subprocess, "run", side_effect=peer):
            decoder_pair.build(self.root/"host", self.root/"graph.pt2", self.root/"graph.onnx",
                               self.dest, planner=self.root/"planner", greedy=True,
                               batch_size=2, max_sessions=4, max_session_mib=12)
            build.assert_called_once()
            verify.assert_called_once()
            self.assertEqual(verify.call_args.args[2:], (2, 12))
            self.assertEqual(verify.call_args.kwargs, {"max_sessions": 4})

    def test_once_and_no_overwrite(self):
        self.build()
        receipt = json.loads((self.dest/"pair.json").read_text())
        self.assertEqual(receipt["planned_from"], "pt2")
        for key in ("onnx", "pt2"):
            for name, digest in receipt["files"].items():
                self.assertEqual(sha(self.dest/key/name), digest)
        with self.assertRaises(FileExistsError):
            self.build()

    def test_failure_discards_both_imports(self):
        original = set(self.root.iterdir())
        for fault in (lambda p: (p/"deploy.json").write_text("changed"),
                      lambda p: (p/"package/worker").write_text("different"),
                      lambda p: (p/"mapping.json").write_text("pt2"),
                      lambda p: (p.parent/"pt2/prefix-plan.json").write_text("{}"),
                      lambda p: (self.root/"graph.onnx").write_text("changed")):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.build(fault)
            self.assertEqual(set(self.root.iterdir()), original)
