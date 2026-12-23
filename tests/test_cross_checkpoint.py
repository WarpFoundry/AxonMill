from copy import deepcopy
import hashlib
import json
import unittest

from axonmill.compilers.cross_checkpoint import evaluate


class CrossCheckpointTest(unittest.TestCase):
    panel = json.dumps({"tokenizer": "test", "letters": {"A": 1},
                        "rows": [{"id": i, "answer": "A"} for i in range(3)]}).encode()

    def capture(self, *choices, key="a"):
        return dict(quality_sha=hashlib.sha256(self.panel).hexdigest(), tokenizer="test",
                    worker_sha256="f" * 64, checkpoint_sha256=key * 64,
                    rows=[dict(id=i, token=k, score=-1.) for i, k in enumerate(choices)])

    def setUp(self):
        self.cases = {k: (self.panel, k * 64, self.capture(1, 2, 2), self.capture(1, 1, 2))
                      for k in "ab"}
        self.runs = {k: self.capture(1, 1, 2, key=k) for k in "ab"}

    def test_no_credit_across_checkpoints_or_questions(self):
        self.runs["a"] = self.capture(1, 1, 1)
        self.runs["b"] = self.capture(1, 2, 1, key="b")
        result = evaluate(self.cases, {"same": self.runs})
        self.assertFalse(result["workers"]["same"]["retained"])
        self.assertEqual(result["checkpoints"]["b"]["unreachable_peer_answers"], 1)
        self.assertEqual(result["workers"]["same"]["cases"]["b"]["lost_peer"], 1)

    def test_union_cannot_qualify_a_mixed_worker(self):
        other = deepcopy(self.runs)
        self.runs["b"]["rows"][1]["token"] = 2
        other["a"]["rows"][1]["token"] = 2
        for report in other.values():
            report["worker_sha256"] = "c" * 64
        result = evaluate(self.cases, {"one": self.runs, "two": other})
        self.assertFalse(any(r["retained"] for r in result["workers"].values()))
        self.assertTrue(all(not r["unreachable_peer_answers"]
                            for r in result["checkpoints"].values()))

    def test_missing_or_swapped_captures(self):
        for bad in ({"a": self.runs["a"]}, self.runs | {"b": self.runs["a"]},
                    self.runs | {"b": dict(self.runs["b"], worker_sha256="d" * 64)},
                    self.runs | {"b": dict(self.runs["b"], worker_sha256=None)}):
            with self.assertRaises(ValueError):
                evaluate(self.cases, {"shared": bad})
        with self.assertRaises(ValueError):
            evaluate(dict.fromkeys("ab", self.cases["a"]), {"shared": self.runs})

    def test_separate_reference_and_candidate_drift(self):
        for capture in (self.cases["a"][3], self.runs["a"]):
            for row in capture["rows"]:
                row.update(reverse=row["token"], reverse_score=row["score"])
        self.cases["a"][3]["rows"][0]["reverse_score"] = -1.5
        result = evaluate(self.cases, {"shared": self.runs})
        self.assertTrue(result["workers"]["shared"]["retained"])
        self.assertEqual(result["checkpoints"]["a"]["peer_score_drift"], [0])
        self.runs["a"]["rows"][0]["reverse_score"] = -2.
        with self.assertRaises(ValueError):
            evaluate(self.cases, {"shared": self.runs})

    def test_incomplete_reverse_pass(self):
        self.cases["b"][3]["rows"][0].update(reverse=1, reverse_score=-1.)
        with self.assertRaisesRegex(ValueError, "partial reverse"):
            evaluate(self.cases, {"shared": self.runs})
