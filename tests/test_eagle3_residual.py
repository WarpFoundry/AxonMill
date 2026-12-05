"""Check package-owned full-precision residual accumulation and target feature lifetimes."""

import importlib.util
import sys
import types
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("transformers"), "requires the optional model worker")
class ResidualTest(unittest.TestCase):
    def test_cached_prefixes_and_taps_use_the_same_stack(self):
        import torch
        from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM
        from axonmill.runtime.eagle3_residual import ResidualTarget

        torch.manual_seed(71)
        cfg = Qwen3Config(vocab_size=24, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=8)
        cfg._attn_implementation = "sdpa"
        model = Qwen3ForCausalLM(cfg).eval().to(torch.bfloat16)

        def rms(x, weight, eps):
            return (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps) * weight).to(x.dtype)

        def fused(x, residual, weight, eps):
            raw = x.float() + residual.float()
            residual.copy_(raw)
            x.copy_(rms(raw, weight, eps))

        library = types.ModuleType("flashinfer.norm")
        library.rmsnorm, library.fused_add_rmsnorm = rms, fused
        with patch.dict(sys.modules, {"flashinfer.norm": library}), torch.inference_mode():
            body = ResidualTarget(model.model, 16)
            logits, taps = body.forward_tapped(torch.tensor([[3, 7, 11]]), DynamicCache(config=cfg), (0, 2))
            cache = DynamicCache(config=cfg)
            body.forward_tapped(torch.tensor([[3, 7]]), cache, (0, 2))
            last, resumed = body.forward_tapped(torch.tensor([[11]]), cache, (0, 2), positions=torch.tensor([[2]]))
            self.assertEqual(cache.get_seq_length(), 3)
            for full, suffix in zip((logits, *taps), (last, *resumed)):
                torch.testing.assert_close(full[:, -1:], suffix, rtol=.02, atol=.02)
            self.assertNotEqual(taps[0].data_ptr(), taps[1].data_ptr())

            # A fused verifier calls each layer directly, bypassing body forward hooks.
            from axonmill.runtime.masked_query_groups import bind
            bind(model)
            mask = torch.triu(torch.full((1, 1, 3, 3), -float("inf"), dtype=torch.bfloat16), diagonal=1)
            ids, positions = torch.tensor([[3, 7, 11]]), torch.arange(3)[None]
            reference, _ = body.forward_tapped(ids, DynamicCache(config=cfg), (), positions=positions, mask=mask)
            shared = ResidualTarget(model.model, 16, grouped_query_rows=True)
            seen = []
            def collect(module, args, kwargs):
                seen.append(kwargs["axonmill_mask_rows"])
            hooks = [layer.self_attn.register_forward_pre_hook(collect, with_kwargs=True) for layer in body.layers]
            try:
                for _ in range(2):
                    actual, _ = shared.forward_tapped(ids, DynamicCache(config=cfg), (), positions=positions, mask=mask)
                    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            finally:
                for hook in hooks:
                    hook.remove()
            first, second = seen[:len(body.layers)], seen[len(body.layers):]
            self.assertEqual(len(second), len(body.layers))
            self.assertTrue(all(row is first[0] for row in first))
            self.assertTrue(all(row is second[0] for row in second))
            self.assertIsNot(first[0], second[0])
            self.assertEqual(set(first[0]), {2})
