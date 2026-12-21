import hashlib
import json
import unittest

from axonmill.compilers.choice_differences import diagnose


class ChoiceDifferences(unittest.TestCase):
    def setUp(self):
        self.labels = dict(prefix="panel", tokenizer="tok", letters=dict(A=1, B=2),
                           rows=[dict(id=i+10, answer="A", choices=2, subject="math") for i in range(3)])
        identity = dict(verified_parameters=2, graph_sha256="plain", weights_sha256="w",
                        worker_sha256="bin", checkpoint_sha256="m", config_sha256="cfg", prefill_rows=64)
        runtime = dict(dtype="torch.bfloat16", kv_dtype="torch.bfloat16", head_dtype="torch.bfloat16",
                       max_len=640, max_tokens=1, temperature=0, ignore_eos=True, prefix=False,
                       sequences=1, tp=1, pp=1, dp=1, speculative=False, quantization=None,
                       reduction=dict(bf16_reduced=False))
        answers = dict(plain=[1, 2, 2], fused=[1, 2, 1], vllm=[1, 1, 1])
        self.raw = json.dumps(dict(panel_sha256="panel", tokenizer_sha256="tok", capacity=640,
                                   orders=["forward", "reverse"], reference=dict(runtime=runtime),
                                   identities=dict(plain=identity, fused=dict(identity, graph_sha256="fused")),
                                   answers=answers)).encode()
        tied = [[1, 5], [2, 5]] + [[n, 0] for n in range(3, 9)]
        clear = [[2, 6], [1, 5]] + tied[2:]
        self.trace = dict(answers_sha256=hashlib.sha256(self.raw).hexdigest(),
                          rows=[dict(index=1, length=64, plain=clear, fused=clear, vllm=tied),
                                dict(index=2, length=65, plain=clear, fused=tied, vllm=tied)])

    def test_distinguish_fusion_and_external_disagreements(self):
        result = diagnose(self.labels, self.raw, self.trace)
        self.assertEqual(result["disagreements"], 1)
        self.assertEqual(result["changed_native_scores"], 1)
        self.assertEqual(result["tied_leaders"], {"fused": 0, "vllm": 1})
        self.assertEqual(result["changes"]["lost"], [11])
        self.assertEqual(result["rows"][0]["fused"]["rival_gap"], 1)

    def test_reject_missing_or_invalid_scores(self):
        with self.assertRaisesRegex(ValueError, "different answer"):
            diagnose(self.labels, self.raw+b" ", self.trace)
        rows = self.trace["rows"]
        for truncated in (rows[:1], rows[::-1], [rows[0], rows[0]]):
            with self.assertRaisesRegex(ValueError, "disagreements"):
                diagnose(self.labels, self.raw, dict(self.trace, rows=truncated))
        for scores in (rows[0]["vllm"], rows[0]["plain"][:-1], rows[0]["plain"][::-1]):
            with self.assertRaises(ValueError):
                diagnose(self.labels, self.raw, dict(self.trace, rows=[dict(rows[0], fused=scores), rows[1]]))
