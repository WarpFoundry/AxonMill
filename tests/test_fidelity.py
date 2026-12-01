import json
import unittest

from axonmill.fidelity import SPEC
from axonmill.search import accepts


class FidelityTest(unittest.TestCase):
    def test_fixed_counts_token_budgets_and_disjoint_episodes(self):
        stages = json.loads(SPEC.read_text())["stages"]
        families = {}
        for name, counts, limit in [
            ("search", (64, 32), 80000),
            ("confirm", (320, 192), 500000),
        ]:
            stage = stages[name]
            self.assertLessEqual(
                sum(v["reference_positions"] for v in stage.values()), limit
            )
            for bank, count in zip(("flat", "agent"), counts):
                self.assertEqual(len(set(stage[bank]["ids"])), count)
                self.assertEqual(stage[bank]["count"], count)
            families[name] = {
                rid.partition("@")[0] for bank in stage.values() for rid in bank["ids"]
            }
        self.assertFalse(families["search"] & families["confirm"])

    def test_agent_regression_cannot_hide_in_pooled_mean(self):
        measured = dict(
            mean_kl=0.003,
            bank_mean_kl={"flat": 0.001, "agent": 0.006},
            worst_shape_speedup=1.1,
            rates={"prefill": 1.1, "decode": 1.2},
        )
        self.assertFalse(accepts(measured, {}, {}))
