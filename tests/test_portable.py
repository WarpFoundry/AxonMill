import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from axonmill.compilers.build_optimizer import build
from tests.test_check_mixed_graphs import fixture


class PortableTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tool = self.root/"planner tool"
        build(self.tool)

    def invoke(self, *args):
        return subprocess.run([self.tool, *args], cwd=self.root, capture_output=True, text=True,
                              env=dict(PATH=os.environ["PATH"], PYTHONPATH=str(self.root)), timeout=10)

    def test_standalone_reproducible(self):
        second = self.root/"second"
        build(second)
        self.assertEqual(second.read_bytes(), self.tool.read_bytes())
        with self.assertRaises(FileExistsError):
            build(self.tool)
        (self.root/"axonmill.py").write_text("raise SystemExit(32)")
        for command in ("decoder-v1", "denoiser-v1", "verify-v1"):
            run = self.invoke(command, "--help")
            self.assertEqual(run.returncode, 0, run.stderr)
        self.assertNotEqual(self.invoke("decoder-v2", "--help").returncode, 0)

    def test_verifier_is_bound_to_executable(self):
        identity = hashlib.sha256(self.tool.read_bytes()).hexdigest()
        data = fixture()
        final = dict(ok=dict(token_ids=[1, 2]))
        for row in data["decoder"]["imports"].values():
            row["stream"] = [dict(partial=dict(position=3, token_ids=[1])), final,
                             dict(partial=dict(accepted_tokens=1)), final, final]
        def write(digest):
            data["optimizer_sha256"] = digest
            for key in ("diffusion", "decoder"):
                data[key]["planner_sha256"] = digest
            (self.root/"report").write_text(json.dumps(data))
        write(identity)
        self.assertEqual(self.invoke("verify-v1", "report").returncode, 0)
        self.assertNotEqual(self.invoke("verify-v1", "report", "--feedback").returncode, 0)
        write("b"*64)
        self.assertIn("this optimizer", self.invoke("verify-v1", "report").stderr)
        data["decoder"]["planner_sha256"] = identity
        (self.root/"report").write_text(json.dumps(data))
        self.assertIn("mixed optimizer", self.invoke("verify-v1", "report").stderr)
