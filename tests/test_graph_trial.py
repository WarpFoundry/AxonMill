import unittest

from axonmill.compilers.graph_trial import interaction, measure, schedules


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


class ScheduleTest(unittest.TestCase):
    def test_group_all_observations_and_keep_tradeoffs(self):
        timings = {"a": (3, 7), "b": (2, 7), "c": (3, 6), "d": (1, 1), "e": (1, 1), "f": (1, 1)}
        runs = {k: dict(device_ms={16: short, 128: long}) for k, (short, long) in timings.items()}
        traces = {k: dict(samples=[dict(local=dict(ids=[3, 4 if k != "d" else 5],
                                                token_logprobs=[-1., -2. if k != "e" else -3.]))])
                  for k in runs}
        choices = {k: dict(answers=[dict(id=1, token=1 if k != "f" else 2)]) for k in runs}
        groups = schedules(traces, choices, runs)
        self.assertEqual(groups[0], dict(members=["a", "b", "c"], frontier=["b", "c"]))
        self.assertEqual([row["frontier"] for row in groups[1:]], [["d"], ["e"], ["f"]])
        del runs["a"]["device_ms"][16]
        with self.assertRaises(ValueError):
            schedules(traces, choices, runs)


class InteractionTest(unittest.TestCase):
    def test_joint_effects(self):
        answers = {name: dict(answers=[dict(id=i, token=t) for i, t in enumerate(tokens)])
                   for name, tokens in zip("blrc", [[1, 1, 1, 1], [1, 2, 2, 1],
                                                    [1, 1, 3, 2], [2, 1, 4, 2]])}
        self.assertEqual(interaction(answers, "blrc"),
                         dict(trials=list("blrc"), total=4, left_changed=2, right_changed=2,
                              joint_changed=3, joint_only=1, restored=1, novel_joint_choice=2))
        for names in ("blrx", "blrr", "blr"):
            with self.assertRaises(ValueError):
                interaction(answers, names)
        answers["c"]["answers"].reverse()
        with self.assertRaises(ValueError):
            interaction(answers, "blrc")
