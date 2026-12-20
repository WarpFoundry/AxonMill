import hashlib
import json
import unittest

from axonmill.compilers.score_differences import compare, margin


class ScoreTest(unittest.TestCase):
    def setUp(self):
        self.data = dict(prompts_sha256="inputs", identity={"weights_sha256": "weights"},
                         generated=2, mismatched_cases=[6], runs=[
            dict(engine=name, samples=[dict(case=6, length=16, ids=[5, winner])])
            for name, winner in (("muxrt", 1), ("vllm", 3), ("vllm", 3), ("muxrt", 1))])
        self.ref = json.dumps(self.data).encode()
        self.row = dict(case=6, length=16, prefix=[5], step=1,
                        muxrt=dict(ids=[5, 1], scores=[[1, 1], [3, 1]]),
                        vllm=dict(ids=[5, 3], scores=[[3, 2], [1, 1]]))
        self.trace = dict(prompts_sha256="inputs", identity={"weights_sha256": "weights"},
                          reference_sha256=hashlib.sha256(self.ref).hexdigest(), rows=[self.row])

    def test_tied_leader(self):
        result = compare(self.ref, self.trace)
        self.assertEqual(result["tied_leaders"], 1)
        self.assertEqual(result["differences"][0]["vllm"]["rival_gap"], 1)
        self.assertIsNone(margin([[2, 3], [4, 1]], 2, 5)["rival_gap"])

    def test_changed_history(self):
        for patch in (dict(step=0), dict(prefix=[7]), dict(case=8), dict(length=32)):
            with self.assertRaises(ValueError):
                compare(self.ref, dict(self.trace, rows=[dict(self.row, **patch)]))
        with self.assertRaises(ValueError):
            compare(self.ref+b" ", self.trace)
        with self.assertRaises(ValueError):
            compare(self.ref, dict(self.trace, rows=[]))

    def test_bad_scores(self):
        for scores in ([[2, 1], [1, 1]], [[1, 4], [1, 3]], [[1, 2], [3, 4]],
                       [[3, 2], [1, 1]], [[1, float("inf")], [3, 1]]):
            with self.assertRaises(ValueError):
                margin(scores, 1, 3)
