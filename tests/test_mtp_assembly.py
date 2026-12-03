import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evidence.mtp.assemble import assemble


class MTPAssemblyTest(unittest.TestCase):
    def test_profile_boundaries_and_shared_checkpoint_identity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for profile in ("ar", "bf16", "int8"):
                src = root / profile
                src.mkdir()
                (src / "weights").write_bytes(b"checkpoint")
                files = ["weights"]
                target = {}
                if profile != "ar":
                    target["speculative_decoding"] = dict(entrypoint="qwen35_mtp:bind",
                                                         options={"draft_vocab_precision": profile})
                    (src / profile).write_text(profile)
                    files.append(profile)
                manifest = dict(abi=1, model="sample", entrypoint="model:build", tasks=["chat"],
                                files=files, targets={"cuda": target})
                (src / "muxrt_model.json").write_text(json.dumps(manifest))
            inputs = (root / "ar", root / "bf16", root / "int8")
            output = root / "release"
            assemble(*inputs, output, "test")
            built = json.loads((output / "muxrt_model.json").read_text())
            targets = built["targets"]["cuda"]
            self.assertEqual([t["profile"] for t in targets], ["ar", "mtp-bf16", "mtp-draft-int8"])
            self.assertEqual(targets[0]["files"], ["weights"])
            self.assertEqual(targets[-1]["files"], ["weights", "int8"])
            self.assertTrue((output / "weights").samefile(inputs[0] / "weights"))
            (inputs[1] / "weights").write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "changes shared file"):
                assemble(*inputs, root / "bad", "test")
            self.assertFalse((root / "bad").exists())
            invalid = json.loads((inputs[0] / "muxrt_model.json").read_text())
            invalid["files"].append("muxrt_model.json")
            (inputs[0] / "muxrt_model.json").write_text(json.dumps(invalid))
            with self.assertRaisesRegex(ValueError, "invalid release payload path"):
                assemble(*inputs, root / "invalid", "test")
            self.assertFalse((root / "invalid").exists())
