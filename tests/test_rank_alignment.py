import hashlib
import json
import unittest

from axonmill.compilers.rank_alignment import compare, gaps


class RankTest(unittest.TestCase):
    def setUp(self):
        self.raw = json.dumps(dict(tokenizer="f"*64, letters=dict(A=1, B=2),
                                   rows=[dict(id=7, choices=2, answer="B")])).encode()
        digest = hashlib.sha256(self.raw).hexdigest()
        self.source = dict(panel_sha256=digest, samples=[dict(id=7, token=2)])
        self.live = dict(panel_sha256=digest, samples=[dict(id=7, answer=2, local=1, peer=2,
                         local_logprob=-1, peer_logprob=-1)], mode="quality", peer="123",
                         greedy_verified=True, text_tokenizer_sha256="f"*64,
                         clamps_before=[0]*3, clamps_after=[0]*3)
        self.plan = dict(panel_sha256=digest, tokenizer="f"*64, orders=["forward", "reverse"],
                         answers=[dict(id=7, token=1)])
        self.peer = [dict(token=2, lp=-1, top=[[1, -1], [2, -1]]) for _ in range(2)]

    def report(self, second):
        return compare(self.raw, self.source, [self.live], [], self.plan,
                       [[[1, 24], second]]*2, self.peer)

    def test_equal_scores_and_truncation(self):
        self.assertEqual(self.report([2, 24])["strict_losses"], [])
        self.assertEqual(self.report([2, 24])["peer_nonfirst"], 1)
        self.assertEqual(self.report([2, 23.875])["strict_losses"], [7])
        self.assertEqual(self.report([3, 24])["strict_disagreements"], 0)
        self.assertEqual(self.report([3, 23])["strict_disagreements"], 1)

    def test_drift(self):
        self.peer[1]["top"] = [[2, -1], [1, -2]]
        self.assertEqual(self.report([2, 24])["peer_reverse_drift"], [7])
        self.peer[1]["token"] = 1
        with self.assertRaises(ValueError):
            self.report([2, 24])

    def test_malformed(self):
        for values in ([[1, 0], [1, -1]], [[2, 1], [1, 1]], [[1, 0], [2, float("nan")]],
                       [[1, 1]], [[1, 0], [True, -1]]):
            with self.assertRaises(ValueError):
                gaps(values, 2)
        self.live["samples"][0]["peer_logprob"] = -2
        with self.assertRaises(ValueError):
            self.report([2, 24])
