from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from axonmill.package import emit
from axonmill.controller import export
from axonmill.source import link, digest
import json


class ArtifactTest(unittest.TestCase):
    def test_release_excludes_input_and_build_bytecode(self):
        from unittest.mock import patch
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            (source / "__pycache__").mkdir(parents=True)
            (source / "__pycache__/original.pyc").write_bytes(b"old")
            (source / "architecture.py").write_text("value = 1")
            def build(staged, stage):
                (staged / "__pycache__").mkdir(exist_ok=True)
                (staged / "__pycache__/architecture.pyc").write_bytes(b"transient")
                return []
            with patch("axonmill.plugins.resolve", return_value=build):
                emit(source, root / "release", "model", [{"plugin":"probe"}])
            files = json.loads((root / "release/muxrt_model.json").read_text())["files"]
            self.assertIn("architecture.py", files)
            self.assertFalse(any("__pycache__" in f or f.endswith(".pyc") for f in files))
            self.assertFalse((root / "release/__pycache__").exists())
            self.assertTrue((source / "__pycache__/original.pyc").exists())

    def test_staged_weight_replacement_and_release_ownership(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            source = work / "source"
            source.mkdir()
            weight = source / "model.safetensors"
            weight.write_bytes(b"original")
            package = work / "package"
            emit(source, package, "trial", [])
            with self.assertRaises(FileExistsError):
                link(weight, package / weight.name)
            staged = package / "replacement"
            staged.write_bytes(b"packed")
            staged.replace(package / weight.name)
            self.assertEqual(weight.read_bytes(), b"original")
            bindings = {"bindings": [{"sm": "sm_120"}]}
            (package / "recipe.json").write_text(json.dumps(bindings))
            receipt = dict(model="published")
            release = work / "release"
            export(package, release, receipt)
            (package / weight.name).write_bytes(b"other")
            self.assertEqual((release / weight.name).read_bytes(), b"packed")
            manifest = json.loads((release / "muxrt_model.json").read_text())
            self.assertIn("sm_120", manifest["targets"]["cuda"]["requires"])
            self.assertTrue(
                all(
                    digest(release / name) == sha
                    for name, sha in receipt["package_sha256"].items()
                )
            )

    def test_staged_snapshot_file_owns_the_blob_after_snapshot_removal(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            snapshot = root / "snapshots" / "revision"
            snapshot.mkdir(parents=True)
            blob = root / "blobs" / "hash"
            blob.parent.mkdir()
            blob.write_bytes(b"weights")
            weight = snapshot / "model.safetensors"
            weight.symlink_to("../../blobs/hash")
            staged = root / "release" / "model.safetensors"
            link(weight, staged)
            weight.unlink()
            blob.unlink()
            self.assertFalse(staged.is_symlink())
            self.assertEqual(staged.read_bytes(), b"weights")
