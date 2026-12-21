import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from axonmill.compilers import compete_streams, text_assets
from axonmill.compilers.artifacts import sha
from axonmill.compilers.prefix import stream_profile


class StreamDeployments(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root/"tokenizer.json").write_text("{}")
        self.one = stream_profile(1, "inherit")
        self.grouped = stream_profile(16, "inherit")

    def base(self, name, profile=None, eos=None):
        base = self.root/name
        (base/"package").mkdir(parents=True)
        manifest = base/"package/muxrt_model.json"
        manifest.write_text(name)
        deploy = dict(models=[dict(path="package", device="gpu", prewarm=False)])
        if profile:
            deploy["direct_stream"] = profile
        (base/"deploy.json").write_text(json.dumps(deploy))
        if eos is not None:
            text_assets.install(self.root, base, dict(schema="decoder-text-v1", eos_token_ids=[eos],
                                tokenizer_sha256=sha(self.root/"tokenizer.json")), sha(manifest))
        return base

    def stage(self, bases, candidate):
        return compete_streams.stage(None, bases, [("other", candidate)], [], self.root/"work")[0]

    def test_existing_control_and_text_survive_selection(self):
        bases = [self.base(name, self.grouped, 2) for name in ("onnx", "pt2")]
        for base, group in zip(bases, self.stage(bases, self.one), strict=True):
            for key, expected in [("original", self.grouped), ("other", self.one)]:
                self.assertEqual(json.loads((group[key]/"deploy.json").read_bytes())["direct_stream"], expected)
                self.assertEqual(text_assets.deployed(group[key]), text_assets.deployed(base))

    def test_implicit_control(self):
        group, = self.stage([self.base("plain")], self.grouped)
        self.assertEqual(json.loads((group["original"]/"deploy.json").read_bytes())["direct_stream"], self.one)
        self.assertIsNone(text_assets.deployed(group["other"]))

    def test_disagreeing_imports(self):
        with self.assertRaisesRegex(ValueError, "different baseline"):
            self.stage([self.base("a", self.grouped, 2), self.base("b", self.grouped, 3)], self.one)

    def test_duplicate_control_and_invalid_assets(self):
        base = self.base("a", self.grouped, 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.stage([base], self.grouped)
        (base/"package/muxrt_model.json").write_text("changed")
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.stage([base], self.one)
        (base/"text.json").unlink()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.stage([base], self.one)
