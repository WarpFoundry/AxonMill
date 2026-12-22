"""The build frontend and the runtime have separate executable identities."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from axonmill.compilers.prefix import graph_command


class InstalledBoundary(unittest.TestCase):
    def test_installer_keeps_native_payload_and_rejects_cross_installation(self):
        with tempfile.TemporaryDirectory(prefix="build root ") as tmp:
            root = Path(tmp)
            native = root/"libexec/muxrt-graph"
            native.mkdir(parents=True)
            host = root/"bin/muxrt"
            host.parent.mkdir()
            for executable in (host, native/"worker"):
                executable.write_text("#!/bin/sh\nexit 42\n")
                executable.chmod(0o755)
            marker = native/"target-ir-v1"
            marker.write_text("graph-target-v1\n")
            original = {p.name: p.read_bytes() for p in native.iterdir()}
            installer = Path(__file__).resolve().parents[1]/"tools/install.sh"
            subprocess.run([installer, root], check=True)
            self.assertEqual({p.name: p.read_bytes() for p in native.iterdir()}, original)
            command = graph_command(host)
            self.assertEqual(command[0], str(root/"bin/axonmill-graph"))
            result = subprocess.run([*command, "--help"], capture_output=True, text=True, check=True)
            self.assertIn("--export-ir", result.stdout)
            result = subprocess.run([*command[:2], native/"worker", "--help"],
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("paired native runtime", result.stderr)
