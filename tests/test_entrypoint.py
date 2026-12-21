"""A checkout must use the same graph commands and policy decisions as the archive."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from axonmill.compilers.build_optimizer import build
from tests.test_select_regions import decoder


class EntryPointTests(unittest.TestCase):
    def test_checkout_matches_archive(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            binary = root / "axonmill"
            build(binary, decoder_only=True)
            report = root / "raw.json"
            report.write_text(json.dumps(decoder()))
            env = dict(os.environ, TMPDIR=folder)
            for args in (["--help"], ["decoder-v1", "--help"],
                         ["select-graph-v1", str(report), "--max-session-mib", "3"]):
                expected = subprocess.check_output([binary, *args], env=env)
                actual = subprocess.check_output(
                    [sys.executable, "-B", "-S", "-m", "axonmill", *args], env=env)
                self.assertEqual(actual, expected)
            self.assertEqual(set(root.iterdir()), {binary, report})

    def test_full_profile_and_legacy_commands(self):
        with tempfile.TemporaryDirectory() as folder:
            binary = Path(folder) / "axonmill"
            build(binary)
            for cmd in ("--help", "denoiser-v1", "verify-v1"):
                args = [cmd] if cmd == "--help" else [cmd, "--help"]
                expected = subprocess.check_output([binary, *args])
                if cmd == "--help":
                    args.insert(0, "--full")
                actual = subprocess.check_output(
                    [sys.executable, "-B", "-S", "-m", "axonmill", *args])
                self.assertEqual(actual, expected)

    def test_existing_experiment_scripts(self):
        output = subprocess.check_output(
            [sys.executable, "-B", "-m", "axonmill", "catalog", "--help"])
        self.assertIn(b"axonmill catalog", output)
