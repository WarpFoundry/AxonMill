from io import BytesIO
import struct
import unittest

import torch

from axonmill.compilers.hybrid_replay import compare, controls, rows_at


def record(role, rows, cols, x):
    data = x.contiguous().view(torch.uint8).numpy().tobytes()
    return BytesIO(struct.pack("<QQQ", role, rows, cols) + data)


class ReplayTest(unittest.TestCase):
    def test_header_does_not_consume_operand(self):
        stream = record(1, 2, 4, torch.zeros(2, 4, dtype=torch.bfloat16))
        self.assertEqual(rows_at(stream, 4), 2)
        self.assertEqual(stream.tell(), 0)
        for suspect in (BytesIO(b""), record(2, 2, 4, torch.zeros(8)), stream):
            with self.assertRaises(ValueError):
                rows_at(suspect, 5)

    def test_control_projection_layouts(self):
        for n, h, paired in ((13, 16, False), (16, 16, True), (17, 3, False)):
            x = torch.arange(n * 2 * h).bfloat16().reshape(n, 2, h)
            wire = x if paired else x.transpose(0, 1)
            stream = record(4 if paired else 5, n, 2 * h, wire)
            self.assertTrue(torch.equal(controls(stream, n, h), x.reshape(n, -1)))
            with self.assertRaises(ValueError):
                controls(BytesIO(stream.getvalue()[:-1]), n, h)

    def test_no_broadcast_or_nonfinite_metrics(self):
        x = torch.tensor([[1., 2.]], dtype=torch.bfloat16)
        self.assertEqual(compare(x, x.flip(1)), [2, 2, 1.])
        for bad in (x[0], x.float(), x * float("nan")):
            with self.assertRaises(ValueError):
                compare(x, bad)

    def test_reduction_audit_preserves_individual_changes(self):
        from axonmill.compilers.reduction_audit import audit
        panel = dict(letters={"A": 1}, rows=[dict(id=i, tokens=[i], answer="A") for i in (1, 2)])
        ref = dict(samples=[dict(id=i, token=i) for i in (1, 2)])
        predict = lambda ids, allow: (ids[0] if allow else 3 - ids[0], 1 if allow else 2)
        result = audit(panel, ref, predict)
        self.assertEqual((result["lost"], result["gained"]), ([1], [2]))
        self.assertEqual(result["policies"]["disabled"]["ties"], 2)
        ref["samples"].reverse()
        with self.assertRaises(ValueError):
            audit(panel, ref, predict)
