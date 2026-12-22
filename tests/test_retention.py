from copy import deepcopy
import hashlib
import json
import unittest

from axonmill.compilers.retention import screen


class RetentionTest(unittest.TestCase):
    def setUp(self):
        self.raw = json.dumps(dict(tokenizer="f"*64, letters=dict(A=1, B=2),
                                   rows=[dict(id=i, choices=2, answer="A") for i in range(3)])).encode()
        panel = dict(panel_sha256=hashlib.sha256(self.raw).hexdigest())
        self.source = dict(panel, samples=[dict(id=i, token=t) for i, t in enumerate([1, 2, 2])])
        self.peer = dict(panel, mode="quality", peer="18789",
                         samples=[dict(id=i, peer=t, answer=1) for i, t in enumerate([2, 1, 2])])
        self.candidate = dict(panel, tokenizer="f"*64, orders=["forward", "reverse"],
                              answers=[dict(id=i, token=1) for i in range(3)])

    def check(self, peers=None, logs=()):
        return screen(self.raw, self.source, peers or [self.peer], {"graph": self.candidate}, logs)

    def test_union(self):
        self.assertTrue(self.check()["candidates"]["graph"]["eligible"])
        for i in range(2):
            self.candidate["answers"][i]["token"] = 2
            out = self.check()["candidates"]["graph"]
            self.assertEqual(out["lost"], [i])
            self.assertFalse(out["eligible"])
            self.candidate["answers"][i]["token"] = 1

    def test_unstable_peer_never_promotes(self):
        other = deepcopy(self.peer)
        other["samples"][2]["peer"] = 1
        for out in (self.check([self.peer, other]), self.check(logs=["question 2 local 1 -> 1 peer 1 -> 2"])):
            self.assertEqual(out["required"], 3)
            self.assertEqual(out["unstable_peer"], [2])
            self.assertFalse(out["candidates"]["graph"]["eligible"])

    def test_live_score_drift(self):
        for row in self.peer["samples"]:
            row["peer_logprob"] = -0.25
        other = deepcopy(self.peer)
        self.assertTrue(self.check([self.peer, other])["candidates"]["graph"]["eligible"])
        other["samples"][1]["peer_logprob"] = -0.26
        result = self.check([self.peer, other])
        self.assertEqual(result["unstable_peer"], [])
        self.assertEqual(result["peer_score_drift"], [1])
        self.assertFalse(result["candidates"]["graph"]["eligible"])
        del other["samples"][1]["peer_logprob"]
        with self.assertRaisesRegex(ValueError, "partial live peer scores"):
            self.check([self.peer, other])

    def test_local_order_error(self):
        out = self.check(logs=["question 0 local 1 -> 2 peer 2 -> 2"])
        self.assertFalse(out["candidates"]["graph"]["eligible"])

    def test_incomplete_or_invalid_score_evidence(self):
        rows = self.candidate["answers"]
        rows[0]["logprob"] = -1.0
        with self.assertRaises(ValueError):
            self.check()
        for row in rows:
            row["logprob"] = -1.0
        self.check()
        for value in [True, None, "0", 0.1, float("nan"), float("-inf")]:
            rows[0]["logprob"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.check()

    def test_binding(self):
        with self.assertRaises(ValueError):
            self.check(logs=["question 4 local 1 -> 1 peer 1 -> 2"])
        self.candidate["answers"].reverse()
        with self.assertRaises(ValueError):
            self.check()
        self.candidate["answers"].reverse()
        self.peer["panel_sha256"] = "0"*64
        with self.assertRaises(ValueError):
            self.check()

    def archived(self):
        return dict(self.peer, text_tokenizer_sha256="f"*64, greedy_verified=True,
                    clamps_before=[0, 0, 0], clamps_after=[0, 0, 0],
                    samples=[dict(row, local=2, local_logprob=-1., peer_logprob=-2., peer=1)
                             for row in self.peer["samples"]])

    def test_archive_adds_requirements_without_replacing_current(self):
        archive = self.archived()
        def run(peers):
            return screen(self.raw, self.source, peers, {"test": self.candidate}, history=[archive])
        with self.assertRaises(ValueError):
            run([])
        self.candidate["answers"][2]["token"] = 2
        result = run([self.peer])
        self.assertEqual(result["historical_only"], [2])
        self.assertEqual(result["candidates"]["test"]["lost"], [2])
        self.assertFalse(result["candidates"]["test"]["eligible"])
        self.candidate["answers"][2]["token"] = 1
        self.assertTrue(run([self.peer])["candidates"]["test"]["eligible"])
        self.assertFalse(run([self.peer, archive])["candidates"]["test"]["eligible"])

    def test_unverified_archive(self):
        for field, value in (("peer", "self"), ("peer", "65536"), ("mode", "timing"),
                             ("text_tokenizer_sha256", "x"), ("clamps_before", [1, 0, 0]),
                             ("clamps_after", [0, 0, False]), ("greedy_verified", False),
                             ("panel_sha256", "bad"), ("samples", [])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                screen(self.raw, self.source, [self.peer], {"test": self.candidate},
                       history=[dict(self.archived(), **{field: value})])
        for field, value in (("id", 2), ("answer", 2), ("peer_logprob", float("nan")), ("peer", True)):
            bad = self.archived()
            bad["samples"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                screen(self.raw, self.source, [self.peer], {"test": self.candidate}, history=[bad])
