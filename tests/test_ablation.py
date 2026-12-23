import hashlib
import json
import unittest

from axonmill.compilers.ablation import compare, screen


class AblationTest(unittest.TestCase):
    raw = json.dumps(dict(tokenizer="t", letters={"A": 1},
                          rows=[dict(id=i, answer="A") for i in range(4)])).encode()

    def capture(self, *values):
        return dict(quality_sha=hashlib.sha256(self.raw).hexdigest(), tokenizer="t",
                    rows=[dict(id=i, token=v, score=-1.) for i, v in enumerate(values)])

    def test_interactions_and_equal_totals(self):
        report = compare(self.raw, self.capture(1, 1, 2, 2), self.capture(1, 2, 1, 2),
                         self.capture(1, 2, 2, 2), self.capture(1, 1, 2, 1), self.capture(2, 1, 2, 1))
        self.assertEqual(report["joint_only"], 1)
        self.assertEqual(report["cancelled"], 1)
        self.assertEqual(report["both"], dict(correct=2, changed=2, disagreements=4,
                                               lost_control=1, lost_peer=2))
        self.assertNotIn("eligible", report)

    def test_incomplete_or_different_capture(self):
        base = self.capture(1, 1, 2, 2)
        for bad in (dict(base, quality_sha="other"), dict(base, tokenizer="other"),
                    self.capture(1), dict(base, rows=base["rows"][::-1]), self.capture(True, 1, 2, 2)):
            with self.assertRaises(ValueError):
                compare(self.raw, base, base, bad, base, base)

    def test_fixed_common_tokens_only(self):
        base = self.capture(1, 1, 2, 2)
        peer = self.capture(1, 1, 1, 1)
        candidate = self.capture(1, 2, 1, 1)
        candidate["rows"][0]["score"] = -1.5
        candidate["rows"][1]["score"] = -99.
        report = screen(self.raw, base, peer, candidate)
        self.assertEqual(report["same_choice"], 1)
        self.assertEqual(report["control_mean_abs_error"], 0.)
        self.assertEqual(report["candidate_mean_abs_error"], .5)
        self.assertEqual(report["candidate"]["lost_control"], 1)
        self.assertNotIn("eligible", report)

    def test_disjoint_and_invalid_scores(self):
        base = self.capture(1, 1, 2, 2)
        other = self.capture(2, 2, 1, 1)
        report = screen(self.raw, base, base, other)
        self.assertEqual(report["same_choice"], 0)
        self.assertIsNone(report["candidate_mean_abs_error"])
        other["rows"][0]["score"] = float("nan")
        with self.assertRaises(ValueError):
            screen(self.raw, base, base, other)
