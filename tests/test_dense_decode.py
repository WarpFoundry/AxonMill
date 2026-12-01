import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from axonmill.package import emit


class PackageInputTest(unittest.TestCase):
    def test_published_packages_cannot_be_overwritten_through_hardlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "muxrt_model.json"
            manifest.write_text("{}")
            with self.assertRaisesRegex(ValueError, "prepared source"):
                emit(root, root / "output", "test", [])
            self.assertEqual(manifest.read_text(), "{}")


class DecodeScoringTest(unittest.TestCase):
    def test_teacher_forcing_uses_prefix_then_each_observed_token_once(self):
        try:
            import torch
            from axonmill.runtime.model import Worker
        except ImportError:
            self.skipTest("worker dependencies are optional")

        class Model:
            config = SimpleNamespace(vocab_size=32)

            def __call__(self, input_ids, **kwargs):
                return SimpleNamespace(
                    logits=input_ids.unsqueeze(-1), past_key_values=input_ids.shape[1]
                )

        class Decoder:
            def prepare(self, cache, capacity):
                return SimpleNamespace(position=cache, limit=capacity)

            def advance(self, token, state):
                position = state.position
                state.position += 1
                assert position < state.limit
                return (token + position).unsqueeze(-1)

        worker = SimpleNamespace(model=Model(), decoder=Decoder(), last_logits={})
        ids = torch.tensor([[4, 8, 12, 16]])
        for start, end, expected in (
            (0, 1, [4]),
            (0, 4, [4, 9, 14, 19]),
            (2, 4, [14, 19]),
        ):
            with self.subTest(span=(start, end)):
                outputs = Worker.replay_logits(worker, ids, start, end)
                self.assertEqual([block.item() for block in outputs], expected)
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            list(Worker.replay_logits(worker, torch.tensor([[1, -1]]), 1, 2))
