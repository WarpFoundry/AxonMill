import random
import unittest

from axonmill.compilers.phase_memory import analyze, pack_bounds, scratch_slots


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

    def test_masks_and_large_interval_search_agree(self):
        rng = random.Random(42)
        for count in (1, 31, 32, 63, 64, 256):
            nodes = [dict(id=i, inputs=rng.choices(range(i), k=rng.randrange(5)) if i else [])
                     for i in range(count)]
            sizes = {i: rng.randrange(1, 65537) for i in range(count) if i % 3}
            # Extra non-scratch nodes do not consume any of the original outputs.
            nodes.extend(dict(id=i, inputs=[]) for i in range(count, 4096))
            masked = pack_bounds(nodes, sizes)
            nodes.append(dict(id=4096, inputs=[]))
            self.assertEqual(pack_bounds(nodes, sizes), masked)

    def test_unsorted_lifetimes_and_inclusive_boundaries(self):
        # The large endpoints enter the first bin before smaller inner
        # intervals. Keep the final readers alive when inserting in the gap.
        nodes = [dict(id=k, inputs=list(args)) for k, args in
                 zip("abcdefg", ("", "aa", "", "c", "", "e", ""), strict=True)]
        sizes = dict(a=2048, b=256, c=512, d=256, e=512, f=256, g=2048)
        self.assertEqual(pack_bounds(nodes, sizes), (2304, [0, 1, 0, 1, 0, 1, 0]))
        nodes[-1]["inputs"] = ["d"]
        total, slots = pack_bounds(nodes, sizes)
        self.assertNotEqual(slots[3], slots[-1])
        self.assertNotEqual(slots[3], slots[4])
        self.assertNotEqual(slots[3], slots[5])
        self.assertEqual(total, 2560)

    def test_recurrent_source_changes_only_continuation_pressure(self):
        self.nodes[0]["reads"] = ["state"]
        self.nodes[-1]["write"] = "state"
        for sample in self.outputs:
            sample["shape"] = [5]
        later = [s.copy() for s in self.outputs]
        trace = dict(nodes=self.nodes, outputs=self.outputs, continuation_outputs=later)
        self.assertEqual(analyze(trace)["continuation"]["borrowed_input_bytes"], 0)
        later[0]["borrowed_state"] = "state"
        report = analyze(trace)
        self.assertEqual(report["peak_payload_bytes"], 30)
        self.assertEqual(report["continuation"]["peak_payload_bytes"], 30)
        self.assertEqual(report["continuation"]["cumulative_payload_bytes"], 30)
        self.assertEqual(report["continuation"]["borrowed_inputs"], ["a"])
        self.assertEqual(report["continuation"]["borrowed_input_bytes"], 10)
        self.assertEqual(scratch_slots(trace), [0, 1, 2, 0])
        for index, changes in [(0, dict(borrowed_state="other")), (0, dict(bytes=1)),
                               (1, dict(borrowed_state="state")), (2, dict(shape=[1, 5]))]:
            invalid = later.copy()
            invalid[index] = dict(invalid[index], **changes)
            with self.assertRaises(ValueError):
                analyze(dict(trace, continuation_outputs=invalid))
        for node, key, value in [(self.nodes[0], "reuse", "dependencies"),
                                 (self.nodes[-1], "write", "other"),
                                 (self.nodes[1], "write", "state")]:
            with self.assertRaises(ValueError):
                analyze(dict(trace, nodes=[dict(n, **{key: value}) if n is node else n for n in self.nodes]))
        later[-1]["shape"] = self.outputs[-1]["shape"] = [1, 5]
        with self.assertRaises(ValueError):
            analyze(trace)

    def test_reject_bad_trace(self):
        for key, value in (("id", "c"), ("bytes", 0), ("bytes", True)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                analyze(dict(nodes=self.nodes, outputs=[dict(self.outputs[0], **{key: value}), *self.outputs[1:]]))
        self.nodes[0]["inputs"] = ["d"]
        with self.assertRaises(ValueError):
            self.analyze()
