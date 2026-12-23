import hashlib
import json
import unittest

from axonmill.compilers.hybrid_screen import shortlist


class PolicyScreenTests(unittest.TestCase):
    def setUp(self):
        self.q = json.dumps(dict(tokenizer="t", letters={"A": 1, "B": 2},
                                 rows=[dict(id=i, answer="A") for i in range(384)])).encode()
        self.panel = dict(options=dict(max_tokens=16), local_source_sha256={"tokenizer.json": "t"},
                          samples=[dict(prompt=[1]*length, warmup=i < 2)
                                   for i in range(10) for length in (16, 128, 512)])
        self.t = json.dumps(self.panel).encode()

    def capture(self, correct=(0,)):
        def trial():
            return [dict(arrival_ns=list(range(1, 17)), ids=[2]*16, token_logprobs=[-1.]*16)
                    for _ in range(30)]
        return dict(tokenizer="t", before=[0]*3, after=[0]*3, first=trial(), repeat=trial(),
                    quality_sha=hashlib.sha256(self.q).hexdigest(), timing_sha=hashlib.sha256(self.t).hexdigest(),
                    rows=[dict(id=i, answer=1, token=t, reverse=t, score=-1., reverse_score=-1.)
                          for i in range(384) for t in [1 if i in correct else 2]])

    def compare(self, *runs, history=None, peer=None):
        return shortlist(self.q, self.t, peer or self.capture(), [history or self.capture()],
                         {"scalar": [self.capture()], "matrix": runs})

    def test_replay_only(self):
        result = self.compare(self.capture((0, 1)), self.capture((0, 1)), peer=self.capture((1,)))
        self.assertEqual(result["replay"], ["matrix"])
        self.assertEqual(result["policies"]["matrix"]["status"], "needs_full_replay")

    def test_composite_policy_has_no_alias(self):
        policy = "delta=ffn-matrix,gqa=mixer-matrix"
        captures = {"scalar": [self.capture()], policy: [self.capture((0, 1))]}
        report = shortlist(self.q, self.t, self.capture(), [self.capture()], captures)
        self.assertIn(policy, report["replay"])
        for alias in ("delta=scalar,gqa=scalar", "gqa=mixer-matrix,delta=ffn-matrix"):
            with self.assertRaises(ValueError):
                shortlist(self.q, self.t, self.capture(), [self.capture()],
                          {**captures, alias: [self.capture()]})

    def test_gains_do_not_offset_losses(self):
        result = self.compare(self.capture((2, 3, 4)), peer=self.capture((2,)), history=self.capture((1,)))
        self.assertEqual(result["replay"], [])
        self.assertEqual(result["shared_peer_losses"], [1])
        run = result["policies"]["matrix"]["captures"][0]
        self.assertEqual((run["correct"], run["lost_control"], run["lost_peer"]), (3, [0], [1]))

    def test_both_stages_both_rounds(self):
        run = self.capture()
        for i in range(6, 30, 3):
            run["first"][i]["arrival_ns"] = list(range(2, 18))
            run["repeat"][i+2]["arrival_ns"][-1] += 1
        run["first"][1]["arrival_ns"] = list(range(100, 116))
        report = self.compare(self.capture(), run)["policies"]["matrix"]
        self.assertEqual(report["status"], "rejected")
        self.assertEqual(report["captures"][1]["slower"], ["first/16/first_token", "repeat/512/decode15"])

    def test_instability(self):
        plan = self.compare(self.capture(), self.capture((0, 2)))["policies"]["matrix"]
        self.assertFalse(plan["matching_outputs"])
        self.assertEqual(plan["status"], "rejected")
        for role in ("peer", "history"):
            run = self.capture()
            run["rows"][1]["score"] = -2.
            self.assertEqual(self.compare(self.capture(), **{role: run})["replay"], [])

    def test_invalid_captures(self):
        for times in ([1]*16, [0]+list(range(1, 16)), [1, 2], [True]*16, list(range(16, 0, -1))):
            bad = self.capture()
            bad["first"][0]["arrival_ns"] = times
            with self.assertRaises(ValueError):
                self.compare(bad)
        for broken in ({"timing_sha": "bad"}, {"before": [0, 1, 0]}, {"tokenizer": "bad"}):
            with self.assertRaises(ValueError):
                self.compare(dict(self.capture(), **broken))
        for plans in ({"unknown": [self.capture()]}, {"scalar": []},
                      {"scalar": [self.capture(), self.capture((1,))]}):
            with self.assertRaises(ValueError):
                shortlist(self.q, self.t, self.capture(), [self.capture()], plans)
