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


class LocalChangesTest(unittest.TestCase):
    def test_equal_totals_hide_local_regression(self):
        from axonmill.compilers.graph_trial import local_changes

        reference = dict(samples=[dict(id=i, answer=1, local=t, local_logprob=-1.)
                                  for i, t in enumerate([1, 2, 3, 1])])
        trial = dict(answers=[dict(id=i, token=t, correct=True)
                              for i, t in enumerate([2, 1, 2, 1])])
        self.assertEqual(local_changes(reference, trial),
                         dict(changed=3, score_changes=None, lost=[0], gained=[1]))
        for i, row in enumerate(trial["answers"]):
            row["logprob"] = -2. if i == 3 else -1.
        self.assertEqual(local_changes(reference, trial)["score_changes"], 1)
        trial["answers"].reverse()
        with self.assertRaises(ValueError):
            local_changes(reference, trial)

    def test_optional_upgrade_check_rejects_local_only_loss(self):
        import hashlib
        import json
        import tempfile
        from contextlib import redirect_stdout
        from io import StringIO
        from pathlib import Path
        from unittest.mock import patch
        from axonmill.compilers.graph_trial import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trial = root / "trial"
            trial.mkdir()
            tok = "f" * 64
            labels = dict(tokenizer=tok, letters=dict(A=1, B=2),
                          rows=[dict(id=7, choices=2, answer="A")])
            raw = json.dumps(labels).encode()
            digest = hashlib.sha256(raw).hexdigest()
            (root / "questions").write_bytes(raw)
            (root / "prompts").write_text(json.dumps(dict(local_source_sha256={"tokenizer.json": tok})))
            (root / "source").write_text(json.dumps(dict(panel_sha256=digest, samples=[dict(id=7, token=2)])))
            capture = dict(panel_sha256=digest, text_tokenizer_sha256=tok, mode="quality",
                           peer="18789", greedy_verified=True, clamps_before=[0]*3, clamps_after=[0]*3,
                           samples=[dict(id=7, answer=1, local=1, peer=2, local_logprob=-1, peer_logprob=-2)])
            (root / "quality.json").write_text(json.dumps(capture))
            report = dict(panel_sha256=digest, tokenizer=tok, orders=["forward", "reverse"],
                          answers=[dict(id=7, token=2)])
            (trial / "quality.json").write_text(json.dumps(report))
            args = ["graph_trial", *(str(root / name) for name in ("prompts", "questions", "source")),
                    str(root), str(trial), "--screen-only"]
            for flags, expected in [([], 0), (["--preserve-local"], 1)]:
                with patch("sys.argv", args + flags), redirect_stdout(StringIO()), self.assertRaises(SystemExit) as err:
                    main()
                self.assertEqual(err.exception.code, expected)
