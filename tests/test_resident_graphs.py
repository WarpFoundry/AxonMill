from copy import deepcopy
import unittest

from axonmill.compilers.resident_graphs import audit, compare


def fixture(credit):
    models = {k: dict(graph_sha256=k*64, weights_sha256=k*64, worker_sha256="e"*64,
                      manifest_sha256=k*64, vocab=256, session_mib=4, peak_mib=512,
                      outside_mib=192, ids=[i, i+1]) for i, k in enumerate("ab")}

    def receipt(peak):
        return dict(backend="cuda-private-async", peak_mib=peak, driver_mib=peak-64,
                    used_bytes=10, high_water_bytes=15, pool_limit_bytes=20, backed_bytes=20)

    def trial(shared):
        return dict(shared=shared, receipts=[receipt(1024-credit)] if shared else [receipt(512)]*2,
                    survivors={"a": {"b": [1, 2]}, "b": {"a": [0, 1]}},
                    samples=[dict(order=order, ids=dict(a=[0, 1], b=[1, 2]),
                                  steps_ns=dict(a=[10, 20], b=[20, 30]),
                                  elapsed_ns=100 if shared else 120) for order in ["ab", "ba"]*2])

    return dict(task="resident-graph-abba", hardware="gpu", host_sha256="f"*64, probe_sha256="c"*64,
                models=models, length=32, decode=1, token_start=4, credit_mib=credit,
                trials=[trial(mode) for mode in (False, True, True, False)])


class ResidentGraphs(unittest.TestCase):
    def test_matched_episodes(self):
        result = compare(fixture(0), fixture(192))
        self.assertTrue(result["repeated_speedup"])
        self.assertTrue(result["reduced_driver_memory"])
        for pair in result["compact"]["comparisons"]:
            self.assertAlmostEqual(pair["median_speedup"], 1.2)
            self.assertAlmostEqual(pair["throughput_ratio"], 1.2)
            self.assertEqual(pair["driver_saved_mib"], 128)

    def test_phase_regression_blocks_combined_gain(self):
        compact = fixture(192)
        for row in compact["trials"][1]["samples"]:
            row["steps_ns"]["a"][0] += 5
        result = compare(fixture(0), compact)
        self.assertFalse(result["repeated_speedup"])
        self.assertEqual(result["compact"]["comparisons"][0]["slower_phases"], ["a.prefill_ms"])

    def test_bad_traces_and_grants(self):
        for change in (
            lambda t: t.update(shared=False),
            lambda t: t["receipts"][0].update(high_water_bytes=21),
            lambda t: t["receipts"][0].update(peak_mib=1024),
            lambda t: t["survivors"]["a"].update(b=[0, 1]),
            lambda t: t["samples"][1].update(order="ab"),
            lambda t: t["samples"][1]["ids"].update(a=[1, 2]),
            lambda t: t["samples"][1]["steps_ns"].update(b=[10]),
            lambda t: t["samples"][1].update(elapsed_ns=79),
        ):
            report = fixture(192)
            change(report["trials"][1])
            with self.assertRaises(ValueError):
                audit(report)

    def test_changed_worker_or_prompt(self):
        baseline = fixture(0)
        for field, value in (("probe_sha256", "1"*64), ("length", 24), ("token_start", 12)):
            changed = fixture(192)
            changed[field] = value
            with self.assertRaises(ValueError):
                compare(baseline, changed)
        with self.assertRaises(ValueError):
            compare(baseline, deepcopy(baseline))
