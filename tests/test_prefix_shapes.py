import unittest

import torch

from axonmill.compilers.prefix_shapes import compare


class PrefixShapes(unittest.TestCase):
    rows = [{"id": 4, "tokens": [6, 5, 3]}, {"id": 9, "tokens": [4, 5, 2, 2]}]
    source = [{"id": 4, "token": 1}, {"id": 9, "token": 1}]

    def test_fixed_position_and_alignment(self):
        calls = []

        def run(ids, position):
            calls.append((ids, position))
            return torch.tensor([0, 1], dtype=torch.bfloat16)

        result = compare(self.rows, self.source, run, 4)
        self.assertEqual([i for _, i in calls], [2, 2, 2, 3])
        self.assertEqual([x[-1] for x, _ in calls], [3, 0, 1, 2])
        self.assertEqual(result["extended"], 1)
        self.assertEqual(result["changed_vectors"], 0)

    def test_shape_and_future_values_are_separate(self):
        def run(ids, pos):
            return torch.tensor([len(ids) - pos, 2], dtype=torch.bfloat16)

        result = compare(self.rows, self.source, run, 4)
        self.assertEqual(result["changed_choices"], 1)
        self.assertEqual(result["suffix_sensitive"], 0)

        def reads_future(ids, pos):
            return torch.tensor([sum(ids[pos + 1:]), 2], dtype=torch.bfloat16)

        result = compare(self.rows, self.source, reads_future, 4)
        self.assertEqual(result["changed_vectors"], 0)
        self.assertEqual(result["suffix_sensitive"], 1)

    def test_reject_untrusted_comparisons(self):
        for scores in ([1, 0], [0, float("nan")], [[0, 1]], [0]):
            with self.assertRaises(ValueError):
                compare(self.rows, self.source, lambda *_: torch.tensor(scores, dtype=torch.bfloat16), 4)
        for rows, refs, tile in (([], [], 4), (self.rows, self.source[::-1], 4),
                                 (self.rows, self.source[:1], 4), (self.rows, self.source, 0),
                                 (self.rows * 2, self.source * 2, 4)):
            with self.assertRaises(ValueError):
                compare(rows, refs, lambda *_: torch.tensor([0, 1], dtype=torch.bfloat16), tile)
