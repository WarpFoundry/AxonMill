import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from axonmill.compilers.runtime_bundle import bundle, sha


class RuntimeStageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.host = root / "bin/muxrt"
        self.helper = root / "libexec/muxrt-graph/stage-runtime-v1"
        self.folder = root / "stage"
        self.folder.mkdir()
        for file in (self.host, self.helper):
            file.parent.mkdir(parents=True)
            file.write_bytes(b"host")
        self.expected = sha(self.host)

    @patch("subprocess.run")
    def test_missing_builder_never_copies_host(self, run):
        self.helper.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "stage-runtime-v1"):
            bundle(self.host, self.folder, self.expected)
        run.assert_not_called()
        self.assertEqual(list(self.folder.iterdir()), [])

    @patch("subprocess.run")
    def test_stage_failure_never_falls_back(self, run):
        run.side_effect = subprocess.CalledProcessError(1, "stage")
        with self.assertRaises(subprocess.CalledProcessError):
            bundle(self.host, self.folder, self.expected)
        run.assert_called_once_with([self.helper, self.folder, self.expected], check=True, timeout=300)
        self.assertFalse((self.folder / "bin").exists())

    @patch("subprocess.run")
    def test_verify_returned_host_and_receipt(self, run):
        staged = self.folder / "bin/muxrt"
        staged.parent.mkdir()
        receipt = self.folder / "runtime.json"
        for digest, data in (("wrong", b"host"), (self.expected, b"other"), (self.expected, b"host")):
            receipt.write_text(json.dumps({"schema": "decoder-runtime-v1", "files": {"bin/muxrt": digest}}))
            staged.write_bytes(data)
            if digest == self.expected and data == b"host":
                bundle(self.host, self.folder, self.expected)
            else:
                with self.assertRaisesRegex(ValueError, "does not match"):
                    bundle(self.host, self.folder, self.expected)
