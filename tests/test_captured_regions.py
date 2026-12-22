import unittest
import torch

from axonmill.compilers.captured_regions import RegionRule, propose

aten = torch.ops.aten


class Chain(torch.nn.Module):
    def forward(self, x):
        y = x.neg().relu()
        return y.neg().relu() + y


def clip_negative(x):
    return x.neg().relu()


def pair(n):
    if n.next.target == aten.relu.default and n.next.args == (n,):
        return (n, n.next), n.args
    return None


class CapturedRegions(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([-3., 0., 7.])
        self.program = torch.export.export(Chain(), (self.x,))
        self.rule = RegionRule("pair", aten.neg.default, pair, clip_negative)

    def test_adjacent_regions_and_shared_output(self):
        before = str(self.program.graph)
        result, selected = propose(self.program, [self.rule])
        self.assertEqual([s.count for s in selected], [2, 2])
        self.assertEqual(str(self.program.graph), before)
        for x in (self.x, -self.x):
            self.assertTrue(torch.equal(result(x), Chain()(x)))

    def test_order_and_non_match(self):
        decline = RegionRule("decline", aten.neg.default, lambda _: None, clip_negative)
        one = RegionRule("one", aten.neg.default, lambda n: ([n], n.args), torch.neg)
        _, selected = propose(self.program, [decline, one, self.rule])
        self.assertEqual([s.rule for s in selected], ["one", "one"])
        _, selected = propose(self.program, [self.rule, one])
        self.assertEqual([s.rule for s in selected], ["pair", "pair"])
        with self.assertRaisesRegex(ValueError, "unique"):
            propose(self.program, [one, one])

    def test_malformed_boundary(self):
        for matcher, reason in [
            (lambda n: ([n], ()), "input boundary"),
            (lambda n: ([n, n.next.next], n.args), "contiguous"),
            (lambda n: ([n, n.next, n.next.next], n.args), "escapes"),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                propose(self.program, [RegionRule("bad", aten.neg.default, matcher, torch.neg)])

    def test_matcher_failure_is_not_silently_ignored(self):
        def broken(n):
            raise RuntimeError(n.name)
        with self.assertRaises(RuntimeError):
            propose(self.program, [RegionRule("broken", aten.neg.default, broken, torch.neg)])
