import unittest

from axonmill.compilers.graph_profile import summarize


class ActivityTest(unittest.TestCase):
    def setUp(self):
        self.lines = []
        for i in range(4):
            t = i * 10000
            entry = "feedback" if i % 2 else "gather_prompt"
            self.lines.extend([f"{t} {t+1000} graph::{entry}()",
                               f"{t+1500} {t+3500} void graph::tiled_projection<4>(int)",
                               f"{t+4000} {t+5000} graph::argmax_token()"])

    def test_separate_phases_and_warmup(self):
        self.lines[1] = "1500 1700 graph::warmup_only()"
        report = summarize(self.lines[::-1], 1, 1)
        for phase, start in (("prefill", "gather_prompt"), ("decode", "feedback")):
            row = report[phase]
            self.assertEqual(row["mean_kernel_us"], {start: 1, "tiled_projection": 2, "argmax_token": 1})
            self.assertEqual(row["mean_gap_us"], 1)
            self.assertEqual(row["mean_span_us"], 5)

    def test_reject_incomplete_or_overlapping_runs(self):
        for lines in (self.lines[:-1], self.lines+["incomplete"], self.lines[1:],
                      self.lines+["10 900 graph::compute()"], self.lines[3:]):
            with self.assertRaises(ValueError):
                summarize(lines, 1, 1)
