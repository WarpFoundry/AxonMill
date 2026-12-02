"""Verify diagnostic precision without changing BF16 parameters or default logits."""

import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires the model worker")
class VocabPrecisionTest(unittest.TestCase):
    def test_optional_output_preserves_a_sub_bf16_difference(self):
        import torch
        from torch import nn
        from types import SimpleNamespace
        from axonmill.runtime.vocab_precision import bind

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            self.skipTest("BF16 mm with FP32 output requires CUDA")
        head = nn.Linear(2, 2, bias=False, device="cuda", dtype=torch.bfloat16)
        model = SimpleNamespace(get_output_embeddings=lambda: head)
        hidden = torch.tensor([[[1, 1 / 1024]]], device="cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            head.weight.copy_(torch.tensor([[1., 0.], [1., .5]], device="cuda"))
            original = head.weight
            baseline = head(hidden)
            self.assertEqual(baseline.tolist(), [[[1., 1.]]])
            bind(model)
            scores = head(hidden)
        self.assertIs(head.weight, original)
        self.assertEqual(head.weight.dtype, torch.bfloat16)
        self.assertEqual(scores.dtype, torch.float32)
        self.assertEqual(scores.tolist(), [[[1., 1. + 1 / 2048]]])
        self.assertEqual(scores.argmax(-1).item(), 1)


if __name__ == "__main__":
    unittest.main()
