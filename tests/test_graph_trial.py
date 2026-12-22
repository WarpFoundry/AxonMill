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


class ShapeBoundsTest(unittest.TestCase):
    def test_intersection_is_not_sufficient(self):
        from axonmill.compilers.graph_trial import shape_bounds
        rows = [dict(id=i, tokens=[1]*n) for i, n in enumerate([9, 10, 14, 16, 24])]
        candidates = dict(a=dict(lost=[0, 2, 3]), b=dict(lost=[1, 3, 4]))
        result = shape_bounds(rows, candidates, 8)
        self.assertEqual(result["fixed"]["minimum_lost"], 3)
        self.assertEqual(result["power_of_two"]["minimum_lost"], 2)
        self.assertEqual(result["combined"]["minimum_lost"], 2)
        self.assertEqual(result["unavoidable"], 1)
        self.assertEqual(result["tail"]["groups"], 3)
        candidates["c"] = dict(lost=[3, 4])
        self.assertEqual(shape_bounds(rows, candidates, 8)["combined"]["minimum_lost"], 1)

    def test_reject_unknown_or_duplicate_prompts(self):
        from axonmill.compilers.graph_trial import shape_bounds
        rows = [dict(id=3, tokens=[1])]
        for panel, ids, tile in [(rows, [2], 8), (rows * 2, [], 8), (rows, [], 0),
                                 ([dict(id=3, tokens=[])], [], 8)]:
            with self.assertRaises(ValueError):
                shape_bounds(panel, {"trial": dict(lost=ids)}, tile)


class ScoredAnswersTest(unittest.TestCase):
    def test_only_equal_scores_compete_on_speed(self):
        runs = {k: dict(device_ms={16: i + 1}) for i, k in enumerate("abcd")}
        traces = {k: dict(samples=[dict(local=dict(ids=[4], token_logprobs=[-1]))]) for k in runs}
        choices = {k: dict(answers=[dict(id=1, token=3)]) for k in runs}
        for k, value in zip("bcd", [-1, -2, -1]):
            choices[k]["answers"][0]["logprob"] = value
        self.assertEqual(schedules(traces, choices, runs), [
            dict(members=["a"], frontier=["a"]), dict(members=["b", "d"], frontier=["b"]),
            dict(members=["c"], frontier=["c"])])
