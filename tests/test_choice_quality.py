import unittest

from axonmill.compilers.choice_quality import score, validate


class ChoiceQualityTest(unittest.TestCase):
    def setUp(self):
        self.labels = dict(prefix="panel", tokenizer="tok", letters=dict(A=1, B=2, C=3),
                           rows=[dict(id=i, answer="A", choices=2, subject="math") for i in range(3)])
        self.answers = dict(plain=[3, 1, 2], fused=[3, 1, 2], vllm=[1, 2, 3])

    def test_paired_changes(self):
        result = score(self.labels, self.answers)
        self.assertEqual(result["totals"]["fused"], dict(correct=1, invalid=1))
        self.assertEqual(result["changes_from"]["vllm"], dict(lost=[0], gained=[1], other=[2]))
        self.assertTrue(result["no_score_drop_vs_vllm"])
        self.assertTrue(result["fusion_ids_equal"])
        self.answers["fused"][1] = 2
        result = score(self.labels, self.answers)
        self.assertFalse(result["no_score_drop_vs_vllm"])
        self.assertFalse(result["fusion_ids_equal"])

    def test_bad_panel(self):
        for predictions in ([True, 1, 3], [1, 2], [1, 2, -1]):
            with self.assertRaises(ValueError):
                score(self.labels, dict(self.answers, plain=predictions))
        self.labels["rows"][0]["answer"] = "C"
        with self.assertRaises(ValueError):
            score(self.labels, self.answers)

    def test_identity(self):
        base = dict(verified_parameters=2, graph_sha256="base", weights_sha256="w",
                    worker_sha256="bin", checkpoint_sha256="m", config_sha256="cfg", prefill_rows=512)
        variant = dict(base, graph_sha256="fused")
        runtime = dict(dtype="torch.bfloat16", kv_dtype="torch.bfloat16", head_dtype="torch.bfloat16",
                       max_len=640, max_tokens=1, temperature=0, ignore_eos=True, prefix=False,
                       sequences=1, tp=1, pp=1, dp=1, speculative=False, quantization=None,
                       reduction=dict(bf16_reduced=False))
        report = dict(panel_sha256="panel", tokenizer_sha256="tok", capacity=640,
                      orders=["forward", "reverse"], identities=dict(plain=base, fused=variant),
                      reference=dict(runtime=runtime))
        validate(self.labels, report)
        for obj, key, value in ((runtime, "speculative", True), (variant, "weights_sha256", "new"),
                                (report, "panel_sha256", "new")):
            old = obj[key]
            obj[key] = value
            with self.assertRaises(ValueError):
                validate(self.labels, report)
            obj[key] = old
