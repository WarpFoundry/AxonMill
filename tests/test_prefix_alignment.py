import hashlib
import json
import unittest

from axonmill.compilers.prefix_alignment import compare


class Prefix(unittest.TestCase):
    def setUp(self):
        self.raw = json.dumps(dict(samples=[dict(prompt=[9])])).encode()
        shared = dict(panel_sha256=hashlib.sha256(self.raw).hexdigest())
        row = dict(case=0, length=1)
        peer = dict(ids=[1, 2, 3], token_logprobs=[-1, -2, -3])
        local = dict(ids=[1, 4, 3], token_logprobs=[-2, -3, -4])
        self.ref = dict(shared, mode="timing", peer="123", greedy_verified=True,
                        samples=[dict(row, peer=peer, local=local)])
        self.run = dict(shared, mode="trace", samples=[dict(row, local=dict(peer))])

    def test_shared_prefix(self):
        result = compare(self.raw, self.ref, {"new": self.run})["runs"]
        self.assertEqual(result["local"]["prefix_tokens"], 1)
        self.assertEqual(result["new"]["prefix_tokens"], 3)
        self.assertEqual(result["new"]["shared_scores"], 1)
        self.assertEqual(result["local"]["shared_mae"], 1)
        self.assertEqual(result["new"]["shared_mae"], 0)

    def test_first_divergence(self):
        self.run["samples"][0]["local"]["ids"] = [2, 2, 3]
        result = compare(self.raw, self.ref, {"new": self.run})["runs"]
        self.assertIsNone(result["local"]["shared_mae"])
        self.assertEqual(result["new"]["first_matches"], 0)

    def test_validate_tail_and_identity(self):
        for scores in [[0], [-1, -2, float("nan")], [-1, -2, 1]]:
            self.run["samples"][0]["local"]["token_logprobs"] = scores
            with self.assertRaises(ValueError):
                compare(self.raw, self.ref, {"new": self.run})
        with self.assertRaises(ValueError):
            compare(self.raw + b" ", self.ref, {"new": self.run})
