import unittest
from unittest.mock import Mock

from axonmill.runtime.verification import decode_slice, greedy_commit


class VerificationTest(unittest.TestCase):
    def test_acceptance_stops_before_unverified_ids(self):
        self.assertEqual(greedy_commit([2, 3], [2, 4, 5], 3), ([2, 4], 1))
        self.assertEqual(greedy_commit([2, 3], [2, 3, 5], 3), ([2, 3, 5], 2))
        self.assertEqual(greedy_commit([2, 3], [2, 3, 5], 3, {2}), ([2], 1))
        self.assertEqual(greedy_commit([2, 3], [2, 3, 5], 1), ([2], 1))

    def test_retains_final_receipt_and_honors_yield(self):
        progress = dict(phase="verify", work=dict(unit="tokens", count=2))
        done = dict(progress, output=[2, 4])
        step = Mock(side_effect=[progress, done])
        self.assertEqual(decode_slice(step, None, max_rounds=3),
                         dict(done, work=dict(unit="tokens", count=4)))
        for kwargs in (dict(yield_requested=lambda: True), dict(budget_ms=0)):
            step = Mock(return_value=progress)
            self.assertEqual(decode_slice(step, None, max_rounds=3, **kwargs), progress)
            step.assert_called_once_with(None)
