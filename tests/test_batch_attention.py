import unittest
from axonmill.compilers.batch_attention import audit


class BatchAttentionTest(unittest.TestCase):
    def setUp(self):
        self.graph = dict(prefix=dict(page_rows=16, fallback=None), nodes=[dict(op="causal_gqa", width=64)])
        self.replies = []
        for i, count in enumerate([8, 11]):
            op = dict(node=0, rows=count, rhs_pages=1, attention_tile_requests=2, attention_tail_requests=i)
            step = dict(phase="prefill", resources=dict(operators=[op]), batch_width=2)
            self.replies.append(dict(id=str(i), ok=dict(token_ids=[1]), trace=[step]))
        self.lines = ["0 1 void graph::batch_attention<8>(int)", "1 2 void graph::batch_attention<1>(int)",
                      "2 3 graph::argmax_token()", "3 4 graph::argmax_token()"]

    def test_partial_tile(self):
        result = audit(self.graph, self.replies, self.lines)
        self.assertEqual((result["launches"], result["unbatched_launches"]), (2, 3))
        self.assertEqual(result["by_phase"], {"prefill": 2})

    def test_activity_must_match(self):
        for bad in (self.lines[1:], self.lines[:-1], self.lines+["incomplete"],
                    [self.lines[0].replace("batch", "causal"), *self.lines[1:]]):
            with self.assertRaises(ValueError):
                audit(self.graph, self.replies, bad)

    def test_invalid_groups(self):
        op = self.replies[0]["trace"][0]["resources"]["operators"][0]
        for key, value in (("attention_tile_requests", 1), ("attention_tile_requests", True),
                           ("attention_tail_requests", 1), ("rhs_pages", 2)):
            original = op[key]
            op[key] = value
            with self.assertRaises(ValueError):
                audit(self.graph, self.replies, self.lines)
            op[key] = original
