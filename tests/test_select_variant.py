import copy
import hashlib
import unittest

from axonmill.compilers.select_variant import qualify, rank


class SelectionTest(unittest.TestCase):
    def setUp(self):
        self.key = hashlib.sha256(b"candidate").hexdigest()
        self.data = dict(hardware="gpu", files={"w": "0"*64}, sdk_sha256="1"*64,
                         worker_sha256="2"*64, seed=10, orders=[[0, 1]]*3,
                         rgb_sha256=["a"*64]*3, variants=[
                             dict(request_ms=[10, 12, 9], descriptor_sha256="b"*64, session_mib=8),
                             dict(request_ms=[8, 9, 7], descriptor_sha256=self.key, session_mib=7)])
        self.test = copy.deepcopy(self.data)
        self.test["seed"] = 100

    def test_confirmation(self):
        self.assertEqual(qualify(self.data, self.test, b"candidate"), self.key)
        for k, v in (("worker_sha256", "f"*64), ("hardware", "other"), ("seed", 13)):
            with self.subTest(key=k), self.assertRaises(ValueError):
                qualify(self.data, dict(self.test, **{k: v}), b"candidate")
        with self.assertRaises(ValueError):
            qualify(self.data, self.test, b"stale")

    def test_fallback_and_bad_samples(self):
        for patch in (dict(session_mib=10), dict(request_ms=[11, 6, 9.1])):
            candidate = copy.deepcopy(self.test)
            candidate["variants"][1].update(patch)
            self.assertEqual(rank(candidate), ("b"*64, "b"*64))
            with self.assertRaises(ValueError):
                qualify(self.data, candidate, b"candidate")
        self.data["variants"][1]["request_ms"][1] = float("nan")
        with self.assertRaises(ValueError):
            rank(self.data)
