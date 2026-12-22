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

    def test_local_order_error(self):
        out = self.check(logs=["question 0 local 1 -> 2 peer 2 -> 2"])
        self.assertFalse(out["candidates"]["graph"]["eligible"])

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
