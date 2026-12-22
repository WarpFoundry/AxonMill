import hashlib
import json
import unittest

from axonmill.compilers.score_alignment import summarize
from axonmill.compilers.source_scores import capture


class Alignment(unittest.TestCase):
    def setUp(self):
        self.raw = json.dumps(dict(rows=[dict(id=7, tokens=[2], answer="A")], letters={"A": 1})).encode()
        base = dict(panel_sha256=hashlib.sha256(self.raw).hexdigest())
        self.run = dict(base, mode="quality", peer="123", samples=[
            dict(id=7, local=1, peer=2, answer=1, local_logprob=-0.55, peer_logprob=-1.25)])
        self.ref = dict(base, samples=[dict(id=7, token=1, scores=[[1, -0.5], [2, -1.5]])])

    def test_own_token(self):
        row = summarize(self.raw, self.ref, self.run)["all"]
        self.assertAlmostEqual(row["local"]["same_id_median_abs"], 0.05)
        self.assertAlmostEqual(row["peer"]["median_abs"], 0.25)
        self.assertIsNone(row["peer"]["same_id_median_abs"])

    def test_invalid(self):
        for key, value in (("peer", 3), ("local_logprob", float("nan")), ("id", 8), ("answer", 0)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize(self.raw, self.ref, dict(self.run, samples=[dict(self.run["samples"][0], **{key: value})]))

    def test_capture(self):
        import torch
        result = capture(self.raw, self.ref, [self.run], lambda _: torch.tensor([0., 2., 1.]))
        a, b = result["samples"][0]["scores"]
        self.assertEqual([a[0], b[0]], [1, 2])
        self.assertAlmostEqual(a[1]-b[1], 1.)
        for logits in ([1., 0., 0.], [0., 1.], [0., 1., float("inf")]):
            with self.assertRaises(ValueError):
                capture(self.raw, self.ref, [self.run], lambda _: torch.tensor(logits))
