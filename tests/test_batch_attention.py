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

    def test_short_direct_tail(self):
        op = dict(node=0, rows=7, rhs_pages=1)
        step = dict(phase="prefill", resources=dict(operators=[op]), batch_width=1)
        rows = [dict(id="0", ok=dict(token_ids=[1]), trace=[step])]
        lines = ["0 1 graph::direct_attention<64>()", "1 2 graph::argmax_token()"]
        self.assertEqual(audit(self.graph, rows, lines)["launches"], 1)
        self.graph["nodes"][0]["width"] = 128
        with self.assertRaisesRegex(ValueError, "short direct"):
            audit(self.graph, rows, lines)

    def test_partial_tile(self):
        result = audit(self.graph, self.replies, self.lines)
        self.assertEqual((result["launches"], result["unbatched_launches"]), (2, 3))
        self.assertEqual(result["by_phase"], {"prefill": 2})

    def test_activity_must_match(self):
        for bad in (self.lines[1:], self.lines[:-1], self.lines+["incomplete"],
                    [self.lines[0].replace("batch", "causal"), *self.lines[1:]]):
            with self.assertRaises(ValueError):
                audit(self.graph, self.replies, bad)

    def test_intermediate_prompt(self):
        self.graph["prefix"].update(skip_prompt_logits=True, last_logits="n1")
        self.graph["nodes"].append(dict(op="linear"))
        marker = dict(node=1, rows=0, skipped_prompt_logits=True)
        op = dict(node=0, rows=8, rhs_pages=1)
        early = dict(phase="prefill", batch_width=1, resources=dict(operators=[op, marker]))
        self.replies[0]["trace"].insert(0, early)
        lines = ["0 1 graph::causal_attention<8>()", "1 2 graph::clear_feedback()", *self.lines]
        self.assertEqual(audit(self.graph, self.replies, lines)["turns"], 3)
        with self.assertRaisesRegex(ValueError, "activity"):
            audit(self.graph, self.replies, lines[0:1]+self.lines)
        marker["node"] = 0
        with self.assertRaisesRegex(ValueError, "omission"):
            audit(self.graph, self.replies, lines)

    def test_omitted_context_still_requires_final_attention(self):
        graph = dict(prefix=dict(page_rows=16, fallback=None, prompt_tail=1,
                                 skip_prompt_logits=True, last_logits="n2"),
                     nodes=[dict(op="embedding"), dict(op="causal_gqa", width=64), dict(op="linear")])
        skipped = dict(node=1, rows=0, skipped_prompt_tail=True)
        blocks = [[dict(node=0, rows=8), skipped, dict(node=2, rows=0, skipped_prompt_logits=True)],
                  [dict(node=0, rows=8), dict(node=1, rows=8, rhs_pages=1)]]
        steps = [dict(phase="prefill", batch_width=1, resources=dict(operators=ops)) for ops in blocks]
        replies = [dict(id="a", trace=steps, ok=dict(token_ids=[1]))]
        lines = ["0 1 graph::clear_feedback()", "1 2 graph::causal_attention<8>()",
                 "2 3 graph::argmax_token()"]
        self.assertEqual(audit(graph, replies, lines)["launches"], 1)
        skipped["rows"] = 8
        with self.assertRaisesRegex(ValueError, "omitted attention"):
            audit(graph, replies, lines)

    def test_invalid_groups(self):
        op = self.replies[0]["trace"][0]["resources"]["operators"][0]
        for key, value in (("attention_tile_requests", 1), ("attention_tile_requests", True),
                           ("attention_tail_requests", 1), ("rhs_pages", 2)):
            original = op[key]
            op[key] = value
            with self.assertRaises(ValueError):
                audit(self.graph, self.replies, self.lines)
            op[key] = original
