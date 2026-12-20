import unittest

from axonmill.compilers.phase_memory import analyze, scratch_slots


class MemoryTest(unittest.TestCase):
    def setUp(self):
        self.nodes = [dict(id=k, op=k, inputs=list(args)) for k, args in
                      zip("abcde", ("", "a", "aa", "bc", "d"), strict=True)]
        self.outputs = [dict(id=n["id"], bytes=10) for n in self.nodes]

    def analyze(self):
        return analyze(dict(nodes=self.nodes, outputs=self.outputs))

    def test_last_use_and_residual_edges(self):
        report = self.analyze()
        self.assertEqual(report["peak_payload_bytes"], 30)
        self.assertEqual(report["peak_at"], "c")
        self.assertEqual(report["cumulative_payload_bytes"], 40)
        self.assertEqual([e["producer"] for e in report["single_use_edges"]], list("bcd"))

    def test_persistent_outputs_and_dead_values(self):
        self.nodes[0]["reuse"] = "dependencies"
        self.nodes[1]["write"] = "state"
        self.nodes[-1]["inputs"] = ["c"]
        result = self.analyze()
        self.assertEqual(result["transient_outputs"], 2)
        self.assertEqual(result["peak_payload_bytes"], 20)
        self.assertEqual(result["single_use_edges"], [])

    def test_peak_can_shift_after_rounding(self):
        self.nodes[2]["inputs"] = ["a", "b"]
        self.nodes[3]["inputs"] = []
        self.outputs[3]["bytes"] = 300
        trace = dict(nodes=self.nodes, outputs=self.outputs)
        report = analyze(trace)
        self.assertEqual((report["peak_at"], report["peak_payload_bytes"]), ("d", 300))
        self.assertEqual((report["peak_aligned_at"], report["peak_aligned_bytes"]), ("c", 768))
        self.assertEqual(analyze(trace, 1)["peak_aligned_bytes"], 300)
        for alignment in (True, 0, -1, 3):
            with self.assertRaises(ValueError):
                analyze(trace, alignment)

    def test_slots_respect_final_reads_and_skip_persistent_outputs(self):
        trace = dict(nodes=self.nodes, outputs=self.outputs)
        self.assertEqual(scratch_slots(trace), [0, 1, 2, 0])
        self.nodes[1]["write"] = "state"
        self.assertEqual(scratch_slots(trace), [0, 1, 0])

    def test_reject_bad_trace(self):
        for key, value in (("id", "c"), ("bytes", 0), ("bytes", True)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                analyze(dict(nodes=self.nodes, outputs=[dict(self.outputs[0], **{key: value}), *self.outputs[1:]]))
        self.nodes[0]["inputs"] = ["d"]
        with self.assertRaises(ValueError):
            self.analyze()
