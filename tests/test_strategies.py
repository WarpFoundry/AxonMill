import unittest
from pathlib import Path

from axonmill.compilers import strategies as api
from axonmill.compilers.select_batch import screen
from tests.test_select_batch import report


class StrategyTests(unittest.TestCase):
    def setUp(self):
        self.request = api.Request(Path("."), dict(graph_sha256="a"*64, weights_sha256="b"*64,
                                                  nested=[1]), 1, 4)

    def test_expand_keeps_independent_plans_and_source_identity(self):
        def rewrite(req):
            req.plan["nested"].append(2)
            yield "rewrite", req.plan

        def branch(req):
            req.plan["nested"].append(3)
            yield "a", req.plan
            req.plan["nested"].append(4)
            yield "b", req.plan

        provider = api.expand([rewrite], branch)
        plans = dict(api.proposals(self.request, [provider]))
        self.assertEqual({k: v["nested"] for k, v in plans.items()},
                         dict(a=[1, 3], b=[1, 3, 4], rewrite=[1, 2],
                              rewrite_a=[1, 2, 3], rewrite_b=[1, 2, 3, 4]))
        self.assertEqual(self.request.plan["nested"], [1])

        def invalid(req):
            if len(req.plan["nested"]) > 1:
                yield "bad", dict(req.plan, weights_sha256="c"*64)

        with self.assertRaisesRegex(ValueError, "source identity"):
            list(api.proposals(self.request, [api.expand([rewrite], invalid)]))

    def test_isolated_producers(self):
        def first(req):
            req.plan["nested"].append(2)
            yield "first", req.plan
            req.plan.clear()

        def second(req):
            yield "second", req.plan

        plans = dict(api.proposals(self.request, [first, second]))
        self.assertEqual(plans["first"]["nested"], [1, 2])
        self.assertEqual(plans["second"]["nested"], [1])
        self.assertEqual(self.request.plan["nested"], [1])

    def test_transform_each_proposal_independently(self):
        def source(req):
            yield "a", req.plan
            yield "b", dict(req.plan, skip=True)

        def change(req):
            req.plan["nested"].append(2)
            return None if req.plan.get("skip") else req.plan

        candidates = api.variants(source, "direct", change)
        plans = dict(api.proposals(self.request, [candidates]))
        self.assertEqual(list(plans), ["a", "a_direct", "b"])
        self.assertEqual(plans["a_direct"]["nested"], [1, 2])
        self.assertEqual(plans["a"]["nested"], [1])
        self.assertEqual(plans["b"]["nested"], [1])
        self.assertEqual(self.request.plan["nested"], [1])
        forged = api.variants(source, "bad", lambda r: dict(r.plan, graph_sha256="0"*64))
        with self.assertRaisesRegex(ValueError, "identity"):
            list(api.proposals(self.request, [forged]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            list(api.proposals(self.request, [candidates, lambda r: [("a_direct", r.plan)]]))

    def test_bad_proposals(self):
        for key in ("graph_sha256", "weights_sha256"):
            def bad(req):
                yield "alternate", dict(req.plan, **{key: "f"*64})

            with self.assertRaisesRegex(ValueError, "identity"):
                list(api.proposals(self.request, [bad]))
        def same(req):
            yield "same", req.plan

        with self.assertRaisesRegex(ValueError, "duplicate"):
            list(api.proposals(self.request, [same, same]))

    def test_two_objectives_same_input(self):
        data = report()
        self.assertEqual(screen(data, 16)["batch_size"], 4)
        memory = api.load("axonmill.compilers.strategies:memory")
        self.assertEqual(screen(data, 16, selector=memory)["batch_size"], 1)
        with self.assertRaisesRegex(ValueError, "ineligible"):
            screen(data, 8, selector=lambda rows: "4")
        data["trials"][0]["burst_ms"][2] = [80]*3
        with self.assertRaisesRegex(ValueError, "ineligible"):
            screen(data, 16, selector=lambda rows: "4")

    def test_missing_metrics_and_bad_callbacks(self):
        rows = [api.Candidate("x", 4, 50)]
        with self.assertRaisesRegex(ValueError, "paired"):
            api.choose(rows, api.speed, None)
        for result in (None, True, 0, [], "other"):
            with self.assertRaises(ValueError):
                api.choose(rows, lambda _: result, None)
        with self.assertRaisesRegex(ValueError, "exceeds budget"):
            api.choose(rows, api.memory, 3)
        for spec in ("", "os.path", "sys:path", "./bad.py:run"):
            with self.assertRaises(ValueError):
                api.load(spec)

    def test_feedback_across_strategies(self):
        def baseline(req):
            yield "base", req.plan

        def retry(req, rows):
            self.assertIsInstance(rows, tuple)
            self.assertEqual(req.plan["nested"], [1])
            if rows[-1].session_mib > req.max_session_mib:
                req.plan["nested"].append(2)
                return "retry", req.plan

        def inspect(name, plan):
            return api.Candidate(name, 6 if plan["nested"] == [1] else 3)

        chosen, rows = api.evaluate(self.request, [baseline], [retry], inspect)
        self.assertEqual(chosen, "retry")
        self.assertEqual([r.session_mib for r in rows], [6, 3])
        with self.assertRaisesRegex(ValueError, "ineligible"):
            api.evaluate(self.request, [baseline], [retry], inspect, lambda _: "base")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            api.evaluate(self.request, [baseline], [lambda req, _: ("base", req.plan)], inspect)
        with self.assertRaisesRegex(ValueError, "identity"):
            api.evaluate(self.request, [], [lambda req, _: ("other", {})], inspect)
        with self.assertRaisesRegex(ValueError, "match proposal"):
            api.evaluate(self.request, [baseline], [], lambda *_: api.Candidate("other", 1))

    def test_grouped_observations_precede_each_search(self):
        rounds = []

        def static(req):
            for name in ("a", "b", "c"):
                yield name, req.plan

        def inspect(items):
            rounds.append([key for key, _ in items])
            return [api.Candidate(key, 1) for key, _ in items]

        def search(req, rows):
            self.assertEqual([row.name for row in rows], list("abcde"[:len(rows)]))
            if len(rows) < 5:
                return "abcde"[len(rows)], req.plan

        chosen, rows = api.evaluate_groups(self.request, [static], [search], inspect, width=2)
        self.assertEqual(chosen, "a")
        self.assertEqual(rounds, [["a", "b"], ["c"], ["d"], ["e"]])
        for bad in (rows[:2], rows[2::-1], rows):
            with self.assertRaisesRegex(ValueError, "match proposal"):
                api.evaluate_groups(self.request, [static], [], lambda items: bad)

    def test_search_only_and_stop(self):
        def search(req, rows):
            if not rows:
                return "first", req.plan
        def inspect(name, plan):
            return api.Candidate(name, 2)
        self.assertEqual(api.evaluate(self.request, [], [search], inspect)[0], "first")
        with self.assertRaisesRegex(ValueError, "no candidates"):
            api.evaluate(self.request, [], [lambda *_: None], inspect)

    def test_independent_pipelines(self):
        def append(req):
            req.plan["nested"].append(2)
            return req.plan

        def finish(req):
            self.assertEqual(req.plan["nested"], [1, 2])
            req.plan["nested"].append(3)
            return req.plan

        skip = api.pipeline("skip", append, lambda req: None, self.fail)
        routes = [skip, api.pipeline("pair", append, finish), api.pipeline("single", append), api.incumbent]
        plans = dict(api.proposals(self.request, routes))
        self.assertEqual({k: v["nested"] for k, v in plans.items()},
                         {"pair": [1, 2, 3], "single": [1, 2], "original": [1]})
        with self.assertRaisesRegex(ValueError, "identity"):
            list(api.pipeline("bad", lambda r: dict(r.plan, weights_sha256=""), self.fail)(self.request))
        with self.assertRaisesRegex(ValueError, "transform"):
            api.pipeline("empty")
