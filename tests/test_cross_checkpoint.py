from copy import deepcopy
import hashlib
import json
import unittest

from axonmill.compilers.cross_checkpoint import evaluate


class CrossCheckpointTest(unittest.TestCase):
    panel = json.dumps({"tokenizer": "test", "letters": {"A": 1},
                        "rows": [{"id": i, "answer": "A"} for i in range(3)]}).encode()

    def capture(self, *choices, key="a"):
        return dict(quality_sha=hashlib.sha256(self.panel).hexdigest(), tokenizer="test",
                    worker_sha256="f" * 64, checkpoint_sha256=key * 64,
                    rows=[dict(id=i, token=k, score=-1.) for i, k in enumerate(choices)])

    def setUp(self):
        self.cases = {k: (self.panel, k * 64, self.capture(1, 2, 2), self.capture(1, 1, 2))
                      for k in "ab"}
        self.runs = {k: self.capture(1, 1, 2, key=k) for k in "ab"}

    def test_source_only_loss_blocks_the_whole_worker(self):
        sources = {key: dict(panel_sha256=hashlib.sha256(self.panel).hexdigest(),
                             tokenizer="test", checkpoint_sha256=key * 64,
                             samples=[dict(id=i, token=1, answer=1, logprob=-1.,
                                           margin=0., gap=0., higher=0)
                                      for i in range(3)]) for key in self.cases}
        self.runs["b"] = self.capture(1, 1, 1, key="b")
        workers = {"one": self.runs}
        self.assertTrue(evaluate(self.cases, workers)["workers"]["one"]["retained"])
        run = evaluate(self.cases, workers, sources=sources)["workers"]["one"]
        self.assertEqual(run["cases"]["a"]["lost_control"], 0)
        self.assertEqual(run["cases"]["a"]["lost_peer"], 0)
        self.assertEqual(run["cases"]["a"]["source"]["lost_source"], 1)
        self.assertFalse(run["retained"])
        self.runs["a"] = self.capture(1, 1, 1)
        self.assertTrue(evaluate(self.cases, workers, sources=sources)["workers"]["one"]["retained"])

    def test_no_credit_across_checkpoints_or_questions(self):
        self.runs["a"] = self.capture(1, 1, 1)
        self.runs["b"] = self.capture(1, 2, 1, key="b")
        result = evaluate(self.cases, {"same": self.runs})
        self.assertFalse(result["workers"]["same"]["retained"])
        self.assertEqual(result["checkpoints"]["b"]["unreachable_peer_answers"], 1)
        self.assertEqual(result["workers"]["same"]["cases"]["b"]["lost_peer"], 1)

    def test_union_cannot_qualify_a_mixed_worker(self):
        other = deepcopy(self.runs)
        self.runs["b"]["rows"][1]["token"] = 2
        other["a"]["rows"][1]["token"] = 2
        for report in other.values():
            report["worker_sha256"] = "c" * 64
        result = evaluate(self.cases, {"one": self.runs, "two": other})
        self.assertFalse(any(r["retained"] for r in result["workers"].values()))
        self.assertTrue(all(not r["unreachable_peer_answers"]
                            for r in result["checkpoints"].values()))

    def test_earlier_peer_only_answers_count_once_and_stay_local(self):
        old = self.capture(1, 1, 1)
        result = evaluate(self.cases, {"same": self.runs}, history={"a": [old, old]})
        worker = result["workers"]["same"]
        self.assertFalse(worker["retained"])
        self.assertEqual(worker["cases"]["a"]["lost_peer"], 0)
        self.assertEqual(worker["cases"]["a"]["required_losses"], [2])
        self.assertEqual(result["checkpoints"]["a"]["history"]["additional"], 1)
        self.assertEqual(result["checkpoints"]["a"]["history"]["differences"],
                         [dict(choices=1, scores_on_same_choice=0)] * 2)
        self.assertEqual(result["checkpoints"]["a"]["unreachable_peer_answers"], 1)
        self.assertEqual(result["checkpoints"]["b"]["unreachable_peer_answers"], 0)
        self.runs["a"] = self.capture(1, 1, 1)
        result = evaluate(self.cases, {"same": self.runs}, history={"a": [old]})
        self.assertTrue(result["workers"]["same"]["retained"])

    def test_history_validation_and_score_drift(self):
        earlier = self.capture(1, 2, 2)
        for r in earlier["rows"]:
            r.update(reverse=r["token"], reverse_score=r["score"])
        earlier["rows"][0]["reverse_score"] = -2.
        result = evaluate(self.cases, {"same": self.runs}, history={"a": [earlier]})
        self.assertEqual(result["checkpoints"]["a"]["history"]["score_drift"], [[0]])
        for key, report in (("a", dict(earlier, quality_sha="wrong")), ("b", earlier),
                            ("a", dict(earlier, rows=[])), ("unknown", earlier)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                evaluate(self.cases, {"same": self.runs}, history={key: [report]})
        earlier["rows"][0]["reverse"] = 2
        with self.assertRaises(ValueError):
            evaluate(self.cases, {"same": self.runs}, history={"a": [earlier]})

    def test_source_comparison_keeps_both_floors(self):
        sources = {key: dict(panel_sha256=hashlib.sha256(self.panel).hexdigest(),
                             tokenizer="test", checkpoint_sha256=key * 64,
                             samples=[dict(id=i, token=t, answer=1, logprob=-1., margin=0.,
                                           gap=float(t != 1), higher=int(t != 1))
                                      for i, t in enumerate((1, 2, 1))]) for key in self.cases}
        self.runs["b"] = self.capture(1, 2, 1, key="b")
        def check():
            return evaluate(self.cases, {"same": self.runs}, sources=sources)
        result = check()["workers"]["same"]
        self.assertFalse(result["retained"])
        self.assertEqual(result["cases"]["b"]["source"]["matches"], 3)
        self.assertEqual(result["cases"]["b"]["source"]["peer_loss_source_below_top"], 1)
        self.assertEqual(result["cases"]["a"]["source"]["lost_source"], 1)
        for field, value in (("margin", -1.), ("higher", 2), ("gap", float("nan")),
                             ("answer", 3), ("logprob", 0.5)):
            previous = sources["a"]["samples"][0].copy()
            sources["a"]["samples"][0][field] = value
            with self.assertRaises(ValueError):
                check()
            sources["a"]["samples"][0] = previous
        sources["a"]["checkpoint_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "source checkpoint"):
            check()
        del sources["a"]
        with self.assertRaisesRegex(ValueError, "source coverage"):
            check()

    def test_missing_or_swapped_captures(self):
        for bad in ({"a": self.runs["a"]}, self.runs | {"b": self.runs["a"]},
                    self.runs | {"b": dict(self.runs["b"], worker_sha256="d" * 64)},
                    self.runs | {"b": dict(self.runs["b"], worker_sha256=None)}):
            with self.assertRaises(ValueError):
                evaluate(self.cases, {"shared": bad})
        with self.assertRaises(ValueError):
            evaluate(dict.fromkeys("ab", self.cases["a"]), {"shared": self.runs})

    def test_separate_reference_and_candidate_drift(self):
        for capture in (self.cases["a"][3], self.runs["a"]):
            for row in capture["rows"]:
                row.update(reverse=row["token"], reverse_score=row["score"])
        self.cases["a"][3]["rows"][0]["reverse_score"] = -1.5
        result = evaluate(self.cases, {"shared": self.runs})
        self.assertTrue(result["workers"]["shared"]["retained"])
        self.assertEqual(result["checkpoints"]["a"]["peer_score_drift"], [0])
        self.runs["a"]["rows"][0]["reverse_score"] = -2.
        with self.assertRaises(ValueError):
            evaluate(self.cases, {"shared": self.runs})

    def test_incomplete_reverse_pass(self):
        self.cases["b"][3]["rows"][0].update(reverse=1, reverse_score=-1.)
        with self.assertRaisesRegex(ValueError, "partial reverse"):
            evaluate(self.cases, {"shared": self.runs})

    def test_fixed_score_population_does_not_relax_retention(self):
        panel = json.loads(self.panel)
        for row, length in zip(panel["rows"], (1, 2, 3)):
            row["tokens"] = [7] * length
        raw = json.dumps(panel).encode()
        for name, (_, manifest, control, peer) in self.cases.items():
            for capture in (control, peer, self.runs[name]):
                capture["quality_sha"] = hashlib.sha256(raw).hexdigest()
            self.cases[name] = raw, manifest, control, peer
            for row in peer["rows"]:
                row.update(reverse=row["token"], reverse_score=row["score"])
            peer["rows"][2]["reverse_score"] = -2.
            control["rows"][0]["score"] = -1.5
        second = deepcopy(self.runs)
        for run in second.values():
            run["worker_sha256"] = "c" * 64
            run["rows"][0]["score"] = -1.25
        second["b"]["rows"][0]["token"] = 2
        workers = {"one": self.runs, "two": second}
        original = evaluate(self.cases, workers)
        result = evaluate(self.cases, workers, score_boundaries=[2, 3])
        self.assertEqual(result["workers"], original["workers"])
        self.assertFalse(result["workers"]["two"]["retained"])
        first, middle, last = result["checkpoints"]["a"]["score_bands"]
        self.assertEqual(first["control_mae"], .5)
        self.assertEqual(first["worker_mae"], {"one": 0., "two": .25})
        self.assertEqual(middle["different_choice"], 1)
        self.assertEqual(last["unstable_peer"], 1)
        self.assertIsNone(last["control_mae"])
        self.assertEqual(result["checkpoints"]["b"]["score_bands"][0]["worker_mae"],
                         {"one": None, "two": None})

    def test_invalid_score_bands(self):
        for bounds in ([1], [4, 2], [2, 2], [2.5], [2]):
            with self.assertRaises(ValueError):
                evaluate(self.cases, {"shared": self.runs}, score_boundaries=bounds)
