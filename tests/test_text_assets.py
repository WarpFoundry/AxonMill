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

    def test_composite_checkpoint_uses_the_language_vocabulary(self):
        path = self.root/"config.json"
        config = dict(vocab_size=128, eos_token_id=3, text_config=dict(vocab_size=42, eos_token_id=2))
        path.write_text(json.dumps(config))
        self.assertEqual(text_assets.settings(self.root)["eos_token_ids"], [2])
        package = self.dest/"package"
        package.mkdir()
        graph = dict(nodes=[dict(shape=[8, 42])])
        manifest = dict(targets=dict(cuda=dict(worker_options=dict(graph=graph))))
        (package/"muxrt_model.json").write_text(json.dumps(manifest))
        text_assets.verify_graph(self.root, self.dest, [])
        config["text_config"] = dict(vocab_size=128)
        path.write_text(json.dumps(config))
        self.assertEqual(text_assets.settings(self.root)["eos_token_ids"], [3])
        with self.assertRaisesRegex(ValueError, "differs"):
            text_assets.verify_graph(self.root, self.dest, [])
        for text in (None, [], {}, dict(vocab_size=True)):
            path.write_text(json.dumps(dict(config, text_config=text)))
            with self.assertRaises(ValueError):
                text_assets.settings(self.root)

    def test_invalid_or_changed_assets(self):
        profile = text_assets.settings(self.root)
        (self.root/"tokenizer.json").write_text('{"changed":true}')
        with self.assertRaisesRegex(ValueError, "different text tokenizer"):
            text_assets.install(self.root, self.dest, profile, "a"*64)
        for eos in ([], -1, 42, True, None, [1, "2"]):
            (self.root/"generation_config.json").write_text(json.dumps(dict(eos_token_id=eos)))
            with self.subTest(eos=eos), self.assertRaises(ValueError):
                text_assets.settings(self.root)


class TextPanelTest(unittest.TestCase):
    def test_invalid_panel_before_loading_optional_dependencies(self):
        for invalid in [[], [1], ["ok", ""], "prompt"]:
            with self.assertRaisesRegex(ValueError, "array"):
                text_assets.check_cases(None, invalid, 5)

    def test_native_encoding_and_limits(self):
        from unittest.mock import Mock, patch
        tokenizer = Mock()
        tokenizer.encode.return_value.ids = [4, 8]
        module = Mock()
        module.Tokenizer.from_file.return_value = tokenizer
        with patch.dict("sys.modules", tokenizers=module):
            self.assertEqual(text_assets.check_cases(Path("."), ["a"], 3), [{"token_ids": [4, 8]}])
            tokenizer.encode.assert_called_once_with("a", add_special_tokens=True)
            tokenizer.no_padding.assert_called_once()
            tokenizer.no_truncation.assert_called_once()
            panel = [dict(text="more", check_steps=3)]
            self.assertEqual(text_assets.check_cases(Path("."), panel, 5),
                             [dict(token_ids=[4, 8], check_steps=3)])
            with self.assertRaisesRegex(ValueError, "room"):
                text_assets.check_cases(Path("."), panel, 4)
            with self.assertRaisesRegex(ValueError, "positive integer"):
                text_assets.check_cases(Path("."), [dict(text="more", check_steps=True)], 5)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                text_assets.check_cases(Path("."), ["a", "b"], 3)
            with self.assertRaisesRegex(ValueError, "room"):
                text_assets.check_cases(Path("."), ["a"], 2)
