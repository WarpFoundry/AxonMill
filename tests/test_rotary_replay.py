from io import BytesIO
import struct
import unittest

import torch

from axonmill.compilers.rotary_replay import compare, replay


def record(theta, rows):
    return struct.pack("<QQQ", theta, len(rows), 2) + torch.tensor(
        rows, dtype=torch.bfloat16).view(torch.uint8).numpy().tobytes()


class RotationTest(unittest.TestCase):
    def test_unit_and_offset(self):
        pos = torch.tensor([0., 1.])
        rows = [[1., 0.], [0.5403023, 0.841471]]
        result = compare(BytesIO(record(10000, rows)), pos, 2, 10000)
        self.assertIsNone(result["first_row"])
        rows[1][0] = 0.
        result = compare(BytesIO(record(10000, rows)), pos, 2, 10000)
        self.assertEqual((result["first_row"], result["different"]), (1, 1))

    def test_invalid_capture(self):
        good = record(10000, [[1., 0.]])
        for raw in (good[:-1], record(2, [[1., 0.]]), record(10000, [[float("nan"), 0.]])):
            with self.assertRaises(ValueError):
                compare(BytesIO(raw), torch.zeros(1), 2, 10000)
        with self.assertRaises(ValueError):
            replay(BytesIO(good), "cpu")
