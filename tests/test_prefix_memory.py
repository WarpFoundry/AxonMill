import unittest

from axonmill.compilers.prefix_memory import layout


class PrefixMemoryTest(unittest.TestCase):
    def setUp(self):
        self.nodes = [dict(id="a", inputs=[]), dict(id="b", inputs=["a"]),
                      dict(id="kv", inputs=["b"], write="kv"),
                      dict(id="logits", inputs=["b", "kv"]),
                      dict(id="sample", inputs=["logits"], write="sample")]
        self.bounds = dict(a=1024, b=256, logits=4096)
        self.plan = dict(last_logits="logits", prefill_rows=16)

    def test_preserve_diagnostics_by_default(self):
        total, result = layout(self.nodes, self.bounds, self.plan)
        self.assertEqual(result, dict(self.plan, scratch_slots=[0, 1, 0]))
        self.assertEqual(total, 4352)

    def test_use_existing_capacity_for_optional_trace(self):
        total, result = layout(self.nodes, self.bounds, self.plan, 256)
        self.assertEqual(total, 1280)
        self.assertEqual(result, dict(self.plan, scratch_slots=[0, 1, 0], diagnostic_rows=4))
        self.assertEqual(self.bounds["logits"], 4096)
        self.assertNotIn("scratch_slots", self.plan)

    def test_no_persistent_or_unknown_slots(self):
        for bad in (dict(kv=256), dict(missing=256), dict(a=-1), dict(b=True)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                layout(self.nodes, dict(self.bounds, **bad), self.plan)
        with self.assertRaisesRegex(ValueError, "bound mismatch"):
            layout(self.nodes, self.bounds, self.plan, 512)
