import copy
import hashlib
import json
import unittest

from axonmill.compilers.stage_effects import _TieConstraints, evaluate


class StageEffectsTest(unittest.TestCase):
    def setUp(self):
        panel = dict(tokenizer="x", letters={"A": 1}, rows=[
            dict(id=i, tokens=[9] * (i+1), answer="A") for i in range(3)])
        self.raw = json.dumps(panel).encode()
        sha = hashlib.sha256(self.raw).hexdigest()

        def capture(*choices):
            return dict(quality_sha=sha, tokenizer="x", checkpoint_sha256="c"*64,
                        worker_sha256="a"*64, rows=[dict(id=i, token=k, score=-1.)
                                                    for i, k in enumerate(choices)])

        self.control = capture(1, 2, 1)
        self.peer = capture(1, 1, 1)
        self.candidate = capture(1, 2, 2)
        a, b = [[1, 5], [2, 5]], [[2, 5], [1, 4]]
        rows = [dict(id=0, rankings=[a, b, a], score=-1.),
                dict(id=1, rankings=[b, b, b], score=-1.)]
        self.trace = dict(quality_sha=sha, checkpoint_sha256="c"*64,
                          candidate_sha256="a"*64, probe_sha256="b"*64,
                          stages=["first", "second"], max_tokens=2, width=2,
                          rows=rows + copy.deepcopy(rows[::-1]))

    def report(self):
        return evaluate(self.raw, self.control, self.peer, self.candidate, self.trace)

    def test_reversal_and_unreachable_answer(self):
        result = self.report()
        self.assertEqual(result["questions"], 2)
        self.assertEqual(result["cuts"][0]["peer_truncated_ties"], 1)
        self.assertEqual(result["cuts"][0]["peer_order_conflict"], [])
        self.assertEqual(result["returned_to_control"], 1)
        self.assertEqual(result["multiple_changes"], 1)
        self.assertEqual(result["unreachable_peer_answers"], 1)
        first, middle, last = result["cuts"]
        self.assertEqual(first["ties"], 1)
        self.assertEqual(middle["first_change"], 1)
        self.assertEqual(middle["first_rank_change"], 1)
        self.assertEqual(middle["strict_transitions"], 0)
        self.assertEqual(middle["lost_peer_below_max"], 2)
        self.assertEqual(middle["lost_control"], 1)
        self.assertEqual(middle["lost_peer"], 2)
        self.assertEqual(last["first_change"], 0)
        self.assertEqual(last["transitions"], 1)
        self.assertEqual(last["changed"], 0)

    def test_rank_drift_before_a_strict_transition(self):
        for row in self.trace["rows"][::3]:
            row["rankings"] = [[[1, 5], [2, 4]], [[1, 6], [2, 4]], [[2, 6], [1, 5]]]
        self.candidate["rows"][0]["token"] = 2
        _, middle, last = self.report()["cuts"]
        self.assertEqual(middle["first_rank_change"], 1)
        self.assertEqual(middle["first_change"], 0)
        self.assertEqual(last["strict_transitions"], 1)

    def test_truncated_tie_is_not_a_proven_gap(self):
        for row in self.trace["rows"][1:3]:
            row["rankings"][1] = [[2, 4], [3, 4]]
        middle = self.report()["cuts"][1]
        self.assertEqual(middle["lost_peer"], 2)
        self.assertEqual(middle["lost_peer_below_max"], 1)

    def test_unstable_or_missing_reverse(self):
        self.trace["rows"][-1]["rankings"][1][0][1] = 6
        with self.assertRaisesRegex(ValueError, "unstable"):
            self.report()
        self.trace["rows"].pop()
        with self.assertRaisesRegex(ValueError, "complete passes"):
            self.report()

    def test_wrong_endpoints(self):
        for obj, field, bad in [(self.control, "token", 2), (self.candidate, "token", 2),
                                (self.candidate, "score", -2.)]:
            row = obj["rows"][0]
            previous, row[field] = row[field], bad
            with self.assertRaisesRegex(ValueError, "endpoint"):
                self.report()
            row[field] = previous

    def test_mismatched_inputs(self):
        for field, value in [("quality_sha", "d"*64), ("checkpoint_sha256", "b"*64),
                             ("candidate_sha256", "b"*64), ("probe_sha256", "bad"),
                             ("stages", ["x", "x"]), ("stages", ["x"]), ("width", 3)]:
            previous, self.trace[field] = self.trace[field], value
            with self.assertRaises(ValueError):
                self.report()
            self.trace[field] = previous

    def test_invalid_interior_ranking(self):
        for row in self.trace["rows"][::3]:
            row["rankings"][1] = [[1, 1], [1, 0]]
        with self.assertRaisesRegex(ValueError, "ranked score"):
            self.report()


class TieConstraintsTest(unittest.TestCase):
    def test_transitive_conflict(self):
        ties = _TieConstraints()
        ties.require(10, 1, [[1, 4], [2, 4], [3, 2]])
        ties.require(20, 2, [[2, 4], [3, 4], [1, 3]])
        ties.require(30, 3, [[1, 4], [3, 4], [2, 0]])
        self.assertCountEqual(ties.conflict(), [10, 20, 30])

    def test_lower_scores_cannot_impose_a_tie_order(self):
        ties = _TieConstraints()
        ties.require(1, 1, [[1, 4], [2, 4], [3, 2]])
        ties.require(2, 2, [[1, 4], [2, 3], [3, 1]])
        ties.require(3, 2, [[1, 4], [3, 3], [4, 1]])
        self.assertEqual(ties.conflict(), [])

    def test_truncated_ranking_can_still_prove_a_conflict(self):
        ties = _TieConstraints()
        ties.require(1, 3, [[1, 4], [2, 4]])
        ties.require(2, 1, [[1, 4], [3, 4]])
        self.assertEqual(ties.truncated, 2)
        self.assertCountEqual(ties.conflict(), [1, 2])
