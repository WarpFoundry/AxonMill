import unittest

from axonmill.compilers.graph_trial import measure


class DeviceTrace(unittest.TestCase):
    def setUp(self):
        self.prompts = [dict(warmup=i == 0) for i in range(3)]
        self.run = dict(panel_sha256="a", samples=[
            dict(case=i, length=16, local=dict(ids=[7])) for i in range(3)])
        self.device = dict(source_sha256="a", samples=[
            dict(case=i, length=16, warmup=i == 0, id=7, stream_ns=ns)
            for i, ns in enumerate([9000000, 1000000, 2000000])])

    def test_raw_median(self):
        self.device["medians_ms"] = [999]
        self.assertEqual(measure(self.prompts, self.run, self.device), {16: 1.5})

    def test_invalid(self):
        for key, value in (("id", 9), ("warmup", True), ("case", 0), ("length", 5), ("stream_ns", 0)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                rows = self.device["samples"].copy()
                rows[1] = dict(rows[1], **{key: value})
                measure(self.prompts, self.run, dict(self.device, samples=rows))
        with self.assertRaises(ValueError):
            measure(self.prompts, self.run, dict(self.device, source_sha256="b"))
        with self.assertRaises(ValueError):
            measure(self.prompts[:-1], self.run, self.device)
