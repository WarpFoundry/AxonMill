from pathlib import Path
import unittest

from axonmill.compilers import strategies
from axonmill.compilers.compete_plans import contiguous_history, explore


class MeasuredPlans(unittest.TestCase):
    def setUp(self):
        self.seed = dict(graph_sha256="a"*64, weights_sha256="b"*64, generation="greedy",
                         fallback=None, prefill_rows=64)
        self.request = strategies.Request(Path("."), self.seed, 1, 4)

    def test_direct_layout_is_an_optional_transform(self):
        provider = strategies.pipeline("direct", contiguous_history)
        choices, rejected, costs = explore(self.request, [provider], [], lambda plans: [1024]*len(plans))
        self.assertEqual(choices["direct"], dict(self.seed, contiguous_history=True))
        self.assertEqual(choices["original"], self.seed)
        self.assertNotIn("contiguous_history", self.seed)
        self.assertEqual(costs, {"original": 1024, "direct": 1024})
        self.assertFalse(rejected)
        for change in (dict(generation=None), dict(fallback="opaque dependency")):
            request = strategies.Request(Path("."), dict(self.seed, **change), 1, 4)
            self.assertEqual(list(provider(request)), [])

    def test_independent_transforms_and_feedback(self):
        groups = []

        def inspect(plans):
            groups.append([p["prefill_rows"] for p in plans])
            return [p["prefill_rows"]*65536 for p in plans]

        def provider(req):
            yield "alias", req.plan
            yield "too_big", dict(req.plan, prefill_rows=65)

        def search(req, rows):
            self.assertEqual([r.session_mib for r in rows[:3]], [4, 5, 2])
            if len(rows) == 3:
                return "adaptive", dict(req.plan, prefill_rows=16)

        pipeline = strategies.pipeline("half", lambda r: dict(r.plan, prefill_rows=32))
        plans, rejected, costs = explore(self.request, [provider, pipeline], [search], inspect)
        self.assertEqual(groups, [[64, 65, 32], [16]])
        self.assertEqual(list(plans), ["original", "half", "adaptive"])
        self.assertEqual(rejected, {"alias": "duplicate of original", "too_big": "session budget"})
        self.assertEqual(costs["adaptive"], 1 << 20)
        self.assertEqual(self.seed["prefill_rows"], 64)

    def test_incompatible_or_ineligible(self):
        for bad in (dict(generation=None), dict(fallback="replay"), dict(weights_sha256="c"*64)):
            with self.subTest(bad), self.assertRaises(ValueError):
                explore(self.request, [lambda r: [("bad", dict(r.plan, **bad))]], [], None)
        for size in (1, 5 << 20):
            with self.assertRaises(ValueError):
                explore(self.request, [lambda r: [("alias", r.plan)]], [], lambda plans: [size])

    def test_repeated_search_cannot_loop(self):
        def search(req, rows):
            return "duplicate", req.plan

        with self.assertRaisesRegex(ValueError, "no distinct"):
            explore(self.request, [], [search], lambda plans: [1])

    def test_duplicate_names_across_sources(self):
        def provider(req):
            return [("half", dict(req.plan, prefill_rows=32))]

        with self.assertRaisesRegex(ValueError, "duplicate"):
            explore(self.request, [provider], [lambda req, rows: provider(req)[0]], lambda plans: [1, 1])
