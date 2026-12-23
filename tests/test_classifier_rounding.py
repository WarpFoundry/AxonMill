import hashlib
import json
import unittest

from axonmill.compilers.classifier_rounding import evaluate, _winner


class ClassifierRoundingTest(unittest.TestCase):
    def test_round_to_even_and_stable_secondary_key(self):
        self.assertEqual(_winner([[1, 1, 1], [3, 1, 1.00390625]], 1), 3)
        self.assertEqual(_winner([[1, -1, -1.00390625], [2, -1, -1]], 1), 2)
        self.assertEqual(_winner([[1, 1, 1], [3, 1, 1]], 1), 1)
        with self.assertRaises(ValueError):
            _winner([[1, 1.0078125, 1.00390625]], 1)

    def test_invalid_groups(self):
        for group in ([], [[2, 1, 1]], [[1, 1, 1], [1, 1, 1]],
                      [[1, 1, 1], [2, 2, 2]], [[1, 1, float("nan")]],
                      [[i, 1, 1] for i in range(1, 17)]):
            with self.assertRaises(ValueError):
                _winner(group, 1)

    def setUp(self):
        self.raw = json.dumps(dict(tokenizer="a", letters={"A": 1, "B": 2},
                                   rows=[dict(id=9, answer="A"), dict(id=8, answer="B")])).encode()

        def capture(a, b):
            return dict(quality_sha=hashlib.sha256(self.raw).hexdigest(),
                        checkpoint_sha256="c"*64, worker_sha256="d"*64, tokenizer="a",
                        rows=[dict(id=i, token=k, reverse=k, answer=t, score=-1, reverse_score=-1)
                              for i, k, t in ((9, a, 1), (8, b, 2))])

        self.base = capture(1, 1)
        self.capture = capture(1, 1)
        self.peers = [capture(1, 1), capture(2, 2)]
        self.groups = [[[1, 5, 5], [2, 5, 5.01]] for _ in range(4)]

    def report(self):
        return evaluate(self.raw, "c"*64, self.base, self.capture, self.groups, self.peers)

    def test_equal_totals_can_swap_losses(self):
        report = self.report()
        self.assertEqual(report["native"]["required_losses"], [8])
        self.assertEqual(report["hypothetical"]["required_losses"], [9])
        self.assertEqual(report["hypothetical"]["lost_control"], 1)

    def test_strict_losses_are_separate(self):
        self.groups[1] = self.groups[2] = [[1, 5, 5]]
        self.assertEqual(self.report()["required_below_max"], [8])

    def test_reverse_drift(self):
        self.groups[-1][-1][2] = 5.001
        with self.assertRaises(ValueError):
            self.report()

    def test_instrumentation_drift(self):
        self.capture["rows"][0].update(score=-2, reverse_score=-2)
        with self.assertRaises(ValueError):
            self.report()
