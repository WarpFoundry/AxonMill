import unittest

from axonmill.report import render
from axonmill.search import accepts


class QualityTest(unittest.TestCase):
    def row(self, mean):
        return dict(mean_kl=mean, p95_kl=mean, max_kl=mean, n_samples=1, n_positions=5)

    def test_gate_uses_unrounded_inclusive_mean(self):
        for mean, passes in [(0.005, True), (0.00500000001, False), (0, True)]:
            metrics = dict(
                self.row(mean),
                rates=dict(prefill=1.1, decode=1.2),
                worst_shape_speedup=1.1,
            )
            self.assertEqual(accepts(metrics, {}, {}), passes)
            metrics["rates"]["decode"] = 0.99
            self.assertFalse(accepts(metrics, {}, {}))

    def test_hide_only_exact_zero(self):
        for mean in (0, 7.13e-12, 0.005, 0.00500000001):
            report = dict(
                tasks=dict(quality=dict(quality=dict(metrics=self.row(mean))), speed={})
            )
            output = render(report, 0.005)
            self.assertEqual("Mean sample KL" in output, mean != 0)
            self.assertEqual("Quality pass" in output, mean <= 0.005)
            if 0 < mean < 1e-8:
                self.assertIn("7.13e-12", output)
