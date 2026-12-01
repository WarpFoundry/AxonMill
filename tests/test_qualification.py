import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from axonmill.qualification import summarize_quality


class CoverageTest(unittest.TestCase):
    def test_requires_every_sample_and_actual_positions(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            flat = root / "flat.jsonl"
            flat.write_text(
                '{"id":"a","input_ids":[1,2]}\n{"id":"b","input_ids":[3]}\n'
            )
            scores = root / "scores.jsonl"
            row = dict(id="a", bank="flat", positions=2, domain="code", kl=0)
            scores.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "needs 1"):
                summarize_quality({"flat": flat}, scores)
            with scores.open("a") as f:
                f.write(json.dumps(dict(row, id="b", positions=1, kl=0.008)) + "\n")
            full = summarize_quality({"flat": flat}, scores)
            self.assertEqual(
                (full["samples"], full["positions"], full["mean_kl"]), (2, 3, 0.004)
            )
            with scores.open("a") as f:
                f.write(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "unexpected sample"):
                summarize_quality({"flat": flat}, scores)
