from dataclasses import replace
from unittest import TestCase

from axonmill.compilers.regions import Pattern, discover


def graph(*steps):
    return dict(nodes=[dict(op=op, args=list(args), shape=[2, 4]) for op, *args in (("input",), *steps)])


class Regions(TestCase):
    pattern = Pattern("pair", ("weight", "x"), (
        ("a", "relu", ("x",), {}),
        ("b", "mul", ("x", "weight"), {}),
        ("out", "add", ("a", "b"), {}),
    ))

    def test_opaque_boundaries(self):
        source = graph(("native", "n0"), ("relu", "n1"))
        invalid = dict(nodes=["n1", "n2"], inputs=["n0"], operation="cross")
        valid = dict(nodes=["n2"], inputs=["n1"], operation="after")
        self.assertEqual(discover(source, [lambda g: [invalid, valid]]), [valid])
        with self.assertRaisesRegex(ValueError, "no compatible"):
            discover(source, [lambda g: [invalid]])

    def test_reordered_diamond_and_shifted_ids(self):
        source = graph(("silu", "n0"), ("mul", "n1", "w0"), ("relu", "n1"), ("add", "n3", "n2"))
        self.assertEqual(discover(source, [self.pattern]), [
            dict(nodes=["n2", "n3", "n4"], inputs=["w0", "n1"], operation="pair")])

    def test_shared_intermediate_and_mismatched_operand(self):
        source = graph(("relu", "n0"), ("mul", "n0", "w0"), ("add", "n1", "n2"), ("mul", "n3", "n1"))
        self.assertEqual(list(self.pattern(source)), [])
        source["nodes"].pop()
        source["nodes"][2]["args"][0] = "w1"
        self.assertEqual(list(self.pattern(source)), [])
        source["nodes"][2]["args"] = ["n0", "n0"]
        self.assertEqual(list(self.pattern(source)), [])

    def test_constraints_and_priorities(self):
        source = graph(("relu", "n0"), ("mul", "n0", "w0"), ("add", "n1", "n2"))
        small = Pattern("one", ("x",), (("y", "relu", ("x",), {}),))
        constrained = replace(self.pattern, accepts=lambda g, b: b["weight"] == "w1")
        self.assertEqual(discover(source, [constrained, small, self.pattern])[0]["operation"], "one")
        self.assertEqual(discover(source, [self.pattern, small]), list(self.pattern(source)))
        source["nodes"][1]["alpha"] = 1
        with self.assertRaisesRegex(ValueError, "no compatible"):
            discover(source, [self.pattern, small])

    def test_isolation_and_invalid_rules(self):
        def unrelated(g):
            g["nodes"].clear()
            return []

        source = graph(("relu", "n0"), ("mul", "n0", "w0"), ("add", "n1", "n2"))
        self.assertEqual(discover(source, [unrelated, self.pattern]), list(self.pattern(source)))
        with self.assertRaisesRegex(ValueError, "disconnected"):
            replace(self.pattern, steps=self.pattern.steps[:2])
        with self.assertRaisesRegex(ValueError, "invalid pattern"):
            replace(self.pattern, inputs=("x",))


class DynamicCoverage(TestCase):
    def test_bounds_and_interior(self):
        from axonmill.compilers.native_regions import row_coverage

        graph = dict(row_range=[2, 5], nodes=[dict(shape=[5, 3])])

        def cases(*counts):
            return [dict(values=[0]*count) for count in counts]

        self.assertEqual(row_coverage(graph, cases(15, 6, 9, 6)), [2, 3, 5])
        for bad in ((6, 15), (6, 9), (6, 8, 15), (6, 9, 15, 18)):
            with self.assertRaises(ValueError):
                row_coverage(graph, cases(*bad))
        self.assertEqual(row_coverage(dict(graph, row_range=[4, 5]), cases(12, 15)), [4, 5])
        self.assertIsNone(row_coverage({}, []))


class IterationCoverage(TestCase):
    def test_grouped_execution_must_match_the_serial_control(self):
        from unittest.mock import patch
        from axonmill.compilers.native_regions import verify_streams

        with patch("axonmill.compilers.native_regions.replay", return_value="ok") as run:
            args = ("host", "base", "trial", [])
            self.assertEqual(verify_streams(*args, []), ("ok", [1]))
            self.assertEqual(run.call_count, 2)
            for count, window in ((3, 3), (16, 16), (33, 16)):
                self.assertEqual(verify_streams(*args, [1, count]), ("ok", [1, window]))
                self.assertEqual([(c.args[1], c.kwargs["turns"]) for c in run.call_args_list[-2:]],
                                 [("base", window), ("trial", window)])
            for failed in (1, 2, 3):
                run.side_effect = ["ok"]*failed + ["changed"]
                with self.assertRaisesRegex(ValueError, "output mismatch"):
                    verify_streams(*args, [1, 17])


    def test_requires_single_and_repeated_steps(self):
        from axonmill.compilers.native_regions import iteration_coverage

        graph = dict(max_iterations=5)
        self.assertEqual(iteration_coverage(graph, [dict(iterations=i) for i in (5, 1, 3)]), [1, 3, 5])
        for counts in ([1], [2, 3], [1, True], [1, 0], [1, 6], [1, None]):
            with self.assertRaises(ValueError):
                iteration_coverage(graph, [dict(iterations=i) for i in counts])
