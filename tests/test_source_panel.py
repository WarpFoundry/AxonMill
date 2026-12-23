import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from axonmill.compilers.source_panel import capture, verify_manifest


class SourcePanelTest(unittest.TestCase):
    def test_manifest_covers_shards_and_checks_bytes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = b""
            for name in ("config.json", "tokenizer.json", "model.safetensors"):
                data = name.encode()
                (root / name).write_bytes(data)
                raw += hashlib.sha256(data).hexdigest().encode() + b"  " + data + b"\n"
            self.assertEqual(verify_manifest(root, raw), hashlib.sha256(raw).hexdigest())
            for altered in (raw + raw, raw.replace(b"config.json", b"../config.json"), b""):
                with self.assertRaises(ValueError):
                    verify_manifest(root, altered)
            (root / "model.safetensors.index.json").write_text('{"weight_map":{"w":"another.safetensors"}}')
            with self.assertRaisesRegex(ValueError, "different shards"):
                verify_manifest(root, raw)
            (root / "model.safetensors").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "changed"):
                verify_manifest(root, raw)

    def test_greedy_tie_and_strict_rank(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional graph environment")
        def panel(ids):
            return json.dumps(dict(letters={"A": 1}, rows=[
                dict(id=i, tokens=[i], answer="A") for i in ids])).encode()

        def predict(ids):
            return torch.tensor([2., 2. - ids[0], 1.5])

        a, b = capture(panel([0, 1]), predict)["samples"]
        self.assertEqual((a["token"], a["margin"], a["gap"], a["higher"]), (0, 0, 0, 0))
        self.assertEqual((b["token"], b["margin"], b["gap"], b["higher"]), (0, .5, 1., 2))
        for ids in ([], [0, 0]):
            with self.assertRaises(ValueError):
                capture(panel(ids), predict)
        with self.assertRaisesRegex(ValueError, "logits"):
            capture(panel([1]), lambda _: torch.tensor([float("nan"), 0.]))
