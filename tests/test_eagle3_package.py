import json
from pathlib import Path
import tempfile
import unittest

from evidence.eagle3.benchmark import stage


class PackageTest(unittest.TestCase):
    def test_chat_dependencies_survive_profile_filtering(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            target, draft, package = root / "target", root / "draft", root / "package"
            target.mkdir()
            draft.mkdir()
            (target / "chat_template.jinja").write_text("test template")
            stage(package, target, draft, "revision", 128, 3, False)
            manifest = json.loads((package / "muxrt_model.json").read_text())
            self.assertIn("chat", manifest["tasks"])
            for profile in manifest["targets"]["cuda"]:
                files = profile.get("files", manifest["files"])
                for required in ("target.py", "chat_request.py", "target/chat_template.jinja"):
                    self.assertIn(required, files)
                    self.assertTrue((package / required).is_file())
