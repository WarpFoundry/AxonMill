"""Exercise the checkout CLI without falling back to a globally installed command."""
import subprocess
import sys
import tomllib
import unittest
from pathlib import Path


class CommandTests(unittest.TestCase):
    def run_cli(self, *args):
        root = Path(__file__).resolve().parents[1]
        return subprocess.run([sys.executable, "-B", "-S", "-m", "axonmill", *args],
                              cwd=root, capture_output=True, text=True)

    def test_release_version(self):
        metadata = Path(__file__).resolve().parents[1] / "pyproject.toml"
        version = tomllib.loads(metadata.read_text())["project"]["version"]
        self.assertRegex(version, r"^\d+\.\d+\.\d+$")
        result = self.run_cli("--version")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), f"AxonMill {version}")

    def test_native_profiles_without_graph_dependencies(self):
        result = self.run_cli("native-profiles", "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--cap-mib", result.stdout)
        self.assertIn("--single", result.stdout)

    def test_policy_screen_without_graph_dependencies(self):
        result = self.run_cli("hybrid-screen", "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--policy", result.stdout)

    def test_graph_dependency_diagnostic(self):
        for command in ("hybrid-plan", "hybrid-bundle", "hybrid-export"):
            with self.subTest(command=command):
                result = self.run_cli(command, "--help")
                self.assertEqual(result.returncode, 2)
                self.assertIn("[graph]", result.stderr)
                self.assertNotIn("Traceback", result.stderr)
