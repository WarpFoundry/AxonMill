import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from axonmill.compilers import text_assets


class TextAssetsTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root/"config.json").write_text('{"vocab_size": 42, "eos_token_id": 2}')
        (self.root/"tokenizer.json").write_text('{}')
        self.dest = self.root/"out"
        self.dest.mkdir()

    def test_generation_override_and_copy(self):
        self.assertEqual(text_assets.settings(self.root)["eos_token_ids"], [2])
        (self.root/"generation_config.json").write_text('{"eos_token_id":[7,5,7]}')
        profile = text_assets.settings(self.root)
        self.assertEqual(profile["eos_token_ids"], [5, 7])
        text_assets.install(self.root, self.dest, profile, "a"*64)
        self.assertEqual(json.loads((self.dest/"text.json").read_bytes()),
                         dict(profile, manifest_sha256="a"*64))
        self.assertEqual((self.dest/"tokenizer.json").read_text(), "{}")

    def test_invalid_or_changed_assets(self):
        profile = text_assets.settings(self.root)
        (self.root/"tokenizer.json").write_text('{"changed":true}')
        with self.assertRaisesRegex(ValueError, "different text tokenizer"):
            text_assets.install(self.root, self.dest, profile, "a"*64)
        for eos in ([], -1, 42, True, None, [1, "2"]):
            (self.root/"generation_config.json").write_text(json.dumps(dict(eos_token_id=eos)))
            with self.subTest(eos=eos), self.assertRaises(ValueError):
                text_assets.settings(self.root)
