import unittest

import torch

from axonmill.compilers.chunk_scan import _blocked, candidate, match, Mismatch
from axonmill.compilers.check_chunk_scan import compare


class Block(torch.nn.Module):
    def forward(self, q, k, v, gain, decay):
        return _blocked(lambda op, *args, **kw: op(*args, **kw), (q, k, v, gain, decay),
                        q.shape[2], q.shape[1], q.shape[3], v.shape[3], 4, q.device)


def capture(length):
    rng = torch.Generator().manual_seed(length)
    q, k = torch.randn(2, 1, 2, length, 5, generator=rng)/4
    v = torch.randn(1, 2, length, 3, generator=rng)
    gain = torch.rand(1, 2, length, generator=rng)
    decay = -torch.rand(1, 2, length, generator=rng)
    inputs = (q, k, v, gain, decay)
    return torch.export.export(Block(), inputs), inputs


class TestChunkScan(unittest.TestCase):
    def test_partial_and_complete_blocks(self):
        for length in [3, 4, 9]:
            with self.subTest(length=length):
                program, inputs = capture(length)
                before = str(program.graph)
                module, matches = candidate(program)
                self.assertEqual(len(matches), 1)
                self.assertEqual(str(program.graph), before)
                self.assertLess(len(list(module.graph.nodes)), len(list(program.graph.nodes)))
                torch.testing.assert_close(module(*inputs), program.module()(*inputs), rtol=1e-5, atol=1e-6)

    def test_writes_and_masks_are_part_of_the_proof(self):
        aten = torch.ops.aten
        for op in [aten.copy_.default, aten.triu.default, aten.select.int, aten.sub.Tensor]:
            with self.subTest(op=op):
                program, _ = capture(9)
                start = next(n for n in program.graph.nodes if n.target == aten.pad.default)
                region, _ = match(start)
                node = next(n for n in region if n.target == op)
                if op == aten.copy_.default:
                    node.args = (node.args[0], node.args[0])
                elif op == aten.sub.Tensor:
                    node.args = node.args[::-1]
                else:
                    node.args = (*node.args[:-1], 0)
                with self.assertRaises(Mismatch):
                    match(start)

    def test_reject_escape(self):
        program, _ = capture(5)
        start = next(n for n in program.graph.nodes if n.target == torch.ops.aten.pad.default)
        region, _ = match(start)
        with program.graph.inserting_after(region[-1]):
            program.graph.call_function(torch.ops.aten.clone.default, (region[1],))
        with self.assertRaisesRegex(Mismatch, "escapes"):
            match(start)

    def test_position_comparison(self):
        a = torch.eye(3)
        b = a.clone()
        b[0, 1] = 2
        self.assertEqual(compare(a, b), dict(changed=[0], last_changed=False, max_absolute=2.))
        b[0, 1] = torch.nan
        with self.assertRaises(ValueError):
            compare(a, b)
