from types import SimpleNamespace
import unittest

from axonmill.compilers.capture_drift import check_replacement, probe


class CaptureTest(unittest.TestCase):
    def test_attention_comes_from_decoder_calls_not_unrelated_softmax(self):
        import torch
        from axonmill.compilers.capture_drift import capture_attention
        from axonmill.compilers.decoder_attention import causal_gqa, causal_sdpa

        class Sample(torch.nn.Module):
            def forward(self, x):
                y = x.softmax(-1)
                for mode in modes:
                    y = y + (causal_gqa(x, x, x, 8) if mode == "eager"
                             else causal_sdpa(x, x, x, 8, False))
                return y

        x = torch.ones(4, 16, dtype=torch.bfloat16)
        for modes in ([], ["eager"], ["sdpa"], ["sdpa", "eager"]):
            program = torch.export.export(Sample(), (x,))
            before = str(program.graph)
            if len(modes) == 1:
                self.assertEqual(capture_attention(program), modes[0])
            else:
                with self.assertRaisesRegex(ValueError, "ambiguous or missing"):
                    capture_attention(program)
            self.assertEqual(str(program.graph), before)

    def test_bind_replacement(self):
        quality = dict(identities={"onnx": dict(manifest_sha256="m", weights_sha256="w")},
                       sources={"onnx": "a", "pt2": "b"})
        pair = dict(schema="decoder-pair-v1", sources={"onnx": "a", "pt2": "c"},
                    files={"package/muxrt_model.json": "m", "package/weights.bin": "w"})
        self.assertEqual(check_replacement(quality, pair), pair["sources"])
        for key in pair["files"]:
            with self.assertRaises(ValueError):
                check_replacement(quality, dict(pair, files={**pair["files"], key: "changed"}))
        with self.assertRaises(ValueError):
            check_replacement(quality, dict(pair, sources={"onnx": "other", "pt2": "c"}))

    def test_last_real_position_and_nonwinning_scores(self):
        import torch

        def model(ids, use_cache):
            self.assertEqual(ids.tolist(), [[2, 1, 0, 0]])
            return SimpleNamespace(logits=torch.nn.functional.one_hot(ids, 3).bfloat16())

        def program(ids):
            logits = torch.nn.functional.one_hot(ids, 3).bfloat16()
            logits[1, 2] = .25
            return logits

        self.assertEqual(probe(model, program, [2, 1], 4, device="cpu"), (1, 1, 1, .25))
        for tokens in ([], [1]*5):
            with self.assertRaises(ValueError):
                probe(model, program, tokens, 4, device="cpu")

    def test_full_forward_checks_boundary_and_audit(self):
        from axonmill.compilers.capture_drift import forward_winners

        audit = dict(checkpoint_sha256="c", config_sha256="g", weights_sha256="w", verified_parameters=2)
        quality = dict(identities={"onnx": audit}, capacity=5, panel_sha256="p", host_sha256="h")
        scores = [[k, 9-k] for k in range(8)]
        row = dict(position=1, top_scores=scores)
        sources = dict(onnx="a", pt2="b")
        trace = dict(audit=audit, panel="p", host="h", sources=sources, mappings=dict(onnx="x", pt2="y"),
                     rows=[row], capacity=5)
        self.assertEqual(forward_winners(trace, quality, sources, [[5, 4]]), [0])
        for change in (dict(rows=[]), dict(rows=[dict(row, position=4)]), dict(capacity=4),
                       dict(mappings=dict(onnx="x", pt2="x")), dict(audit=dict(audit, weights_sha256="z")),
                       dict(sources=dict(sources, pt2="other")), dict(rows=[dict(row, top_scores=scores[::-1])])):
            with self.assertRaises(ValueError):
                forward_winners(dict(trace, **change), quality, sources, [[5, 4]])

    def test_forward_ranking_retains_tie_order_and_real_position(self):
        import torch
        from axonmill.compilers.capture_drift import rank_forward

        def program(ids):
            self.assertEqual(ids.tolist(), [4, 0, 0, 0])
            out = torch.zeros((4, 10), dtype=torch.bfloat16)
            out[1, 9] = 3
            out[3, 5] = 10
            return out

        scores, = rank_forward(program, [[4, 0]], 4, device="cpu")
        self.assertEqual(scores, [[9, 3.]] + [[i, 0.] for i in range(7)])
        for invalid in ([], [1]*5):
            with self.assertRaises(ValueError):
                rank_forward(program, [invalid], 4, device="cpu")
        for dtype, score in ((torch.float32, 1), (torch.bfloat16, float("nan"))):
            with self.assertRaises(ValueError):
                rank_forward(lambda ids: torch.full((4, 10), score, dtype=dtype), [[1]], 4, device="cpu")
