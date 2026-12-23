import hashlib
import json
import unittest

from axonmill.compilers.rejection import reject


class RejectionTest(unittest.TestCase):
    def setUp(self):
        self.raw = json.dumps(dict(tokenizer="t", letters=dict(A=1, B=2), rows=[
            dict(id=i, answer="A", choices=2, tokens=[100+i]) for i in range(4)])).encode()
        stamp = hashlib.sha256(self.raw).hexdigest()
        self.source = dict(panel_sha256=stamp, samples=[
            dict(id=i, token=v) for i, v in enumerate([1, 2, 2, 2])])
        def capture(values):
            return dict(panel_sha256=stamp, text_tokenizer_sha256="t", greedy_verified=True,
                        mode="quality", peer="18879", clamps_before=[0]*3, clamps_after=[0]*3,
                        samples=[dict(id=i, answer=1, peer=v, local=1, peer_logprob=-1.,
                                      local_logprob=-1.) for i, v in enumerate(values)])
        self.live = capture([1, 1, 2, 2])
        self.old = capture([1, 2, 1, 2])

    def run_probe(self, generate):
        return reject(self.raw, self.source, [self.live], generate, history=[self.old])

    def test_rejects_on_archived_loss(self):
        calls = []
        def generate(prompt):
            calls.append(prompt)
            return 2 if prompt == (102,) else 1
        result = self.run_probe(generate)
        self.assertEqual(calls, [(101,), (102,)])
        self.assertEqual((result["first_loss"], result["status"]), (2, "rejected"))

    def test_survivors_are_never_qualified(self):
        result = self.run_probe(lambda _: 1)
        self.assertEqual(result["checked"], 3)
        self.assertEqual(result["status"], "needs_full_replay")
        self.assertNotIn("eligible", result)

    def test_invalid_capture_fails_before_inference(self):
        self.old["panel_sha256"] = ""
        with self.assertRaises(ValueError):
            self.run_probe(lambda _: self.fail())

    def test_invalid_token_is_an_error(self):
        with self.assertRaises(ValueError):
            self.run_probe(lambda _: True)
