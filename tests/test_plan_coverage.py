"""Internal plan estimates must preserve both imports, orders and both external peers."""
from copy import deepcopy
import unittest

from axonmill.compilers.decoder_suite import LENGTHS, plan_coverage


class PlanCoverage(unittest.TestCase):
    def setUp(self):
        names = ("seed", "fast", "wrong")
        scores = {name: {"failures": []} for name in names}
        self.policy = dict(selected="seed", max_session_mib=4,
                           scores=dict(screen=scores, holdout=deepcopy(scores)))
        self.policy["scores"]["holdout"]["wrong"]["failures"] = ["first_tokens"]
        runs = []
        for order in (names, names[::-1], names, names[::-1]):
            for name in order:
                time = dict(seed=10, fast=8, wrong=2)[name]
                runs.append(dict(name=name, first_ns=[[10]]*3, next15_ns=[[time]]*3))
        run = dict(generated=16, prompt_lengths=list(LENGTHS), runs=runs,
                   artifacts={k: dict(session_mib=4) for k in names})
        self.reports = [run, deepcopy(run)]
        metric = dict(first_speedup=2, decode_speedup=1)
        self.peers = {k: dict(by_prompt_tokens={str(n): dict(metric, by_order={"second": dict(metric)})
                                                for n in LENGTHS}) for k in ("vllm", "sglang")}
        self.peers["sglang"]["by_prompt_tokens"]["512"]["by_order"]["second"]["decode_speedup"] = .8

    def coverage(self):
        return plan_coverage(self.policy, self.reports, self.peers)

    def test_only_consistent_eligible_plan(self):
        value = self.coverage()
        self.assertEqual(value["consistent_candidates"], ["fast"])
        cell = value["cells"]["decode@512"]
        self.assertEqual((cell["required"], cell["consistent_gain"], cell["fastest_observed_gain"]),
                         (1.25, 1.25, 5))
        self.reports[1]["runs"][-2]["next15_ns"][-1] = [9]
        self.assertEqual(self.coverage()["consistent_candidates"], [])

    def test_no_phase_compensation_or_unequal_budgets(self):
        self.reports[1]["runs"][1]["first_ns"][0] = [21]
        self.assertEqual(self.coverage()["consistent_candidates"], [])
        self.reports[0]["generated"] = 17
        with self.assertRaisesRegex(ValueError, "16-token"):
            self.coverage()
