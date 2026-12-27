import unittest

from axonmill.compilers.mixed_plan import graph, residency


class MixedPlan(unittest.TestCase):
    def setUp(self):
        self.text = dict(num_hidden_layers=40, num_experts=256, num_experts_per_tok=8,
                         hidden_size=2048, moe_intermediate_size=512, ple_layer_ids=[2],
                         layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 10)

    def test_layer_order(self):
        ops = graph(self.text)
        self.assertEqual(len(ops), 81)
        self.assertEqual(ops[2:4], [[1, "ngram_lookup"], [1, "linear_attention"]])
        self.assertEqual(ops[-2:], [[39, "full_attention"], [39, "routed_shared_mlp"]])
        self.text["layer_types"][19] = "unknown"
        with self.assertRaisesRegex(ValueError, "layer 19"):
            graph(self.text)

    def test_maximum_whole_triples(self):
        for budget in (4096, 6992, 12288, 16384):
            a = residency(self.text, budget, 24)
            self.assertLessEqual(a["device_mib"], budget)
            self.assertEqual(a["slot_bytes"], 1769472)
            self.assertGreater(3536 * 2**20 + (a["expert_slots"] + 1)*a["slot_bytes"],
                               budget * 2**20)
        self.assertEqual(residency(self.text, 6992, 32)["expert_slots"], 2048)
        self.assertEqual(residency(self.text, 65536, 32)["expert_slots"], 10240)

    def test_reject_invalid_budget_or_chunk(self):
        for budget, chunk in [(3549, 1), (12288, 33), (8192, 0), (8192, True)]:
            with self.assertRaises(ValueError):
                residency(self.text, budget, chunk)
