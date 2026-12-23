"""Check fused BF16 projections against the unchanged Qwen3 SDPA/cache contract."""

import copy
import importlib.util
import unittest

@unittest.skipUnless(importlib.util.find_spec("transformers"), "requires the optional model worker")
class Qwen3Projections(unittest.TestCase):
    def test_cached_gqa_logits_and_crop(self):
        import torch
        from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM
        from axonmill.runtime.projections import bind_qwen3

        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        for bias in (False, True):
            with self.subTest(bias=bias), torch.inference_mode():
                torch.manual_seed(34)
                cfg = Qwen3Config(vocab_size=64, hidden_size=48, intermediate_size=112,
                                  num_attention_heads=6, num_key_value_heads=2, head_dim=8,
                                  num_hidden_layers=2, attention_bias=bias)
                cfg._attn_implementation = "sdpa"
                ref = Qwen3ForCausalLM(cfg).to(torch.bfloat16).eval()
                model = copy.deepcopy(ref)
                receipt = bind_qwen3(model, gate_up=not bias)
                self.assertEqual(receipt["attention_layers"], 2)
                self.assertEqual(receipt["mlp_layers"], 0 if bias else 2)
                self.assertEqual(sum(p.numel() for p in model.parameters()),
                                 sum(p.numel() for p in ref.parameters()))
                a, b = (DynamicCache(config=cfg) for _ in range(2))
                for tokens, keep in [([3, 5, 2, 4], 4), ([9, 7, 1], 5), ([6, 1], 7)]:
                    ids = torch.tensor([tokens])
                    x = ref(ids, past_key_values=a).logits
                    y = model(ids, past_key_values=b).logits
                    torch.testing.assert_close(x, y, rtol=0, atol=0)
                    for l, r in zip(a.layers, b.layers):
                        torch.testing.assert_close(l.keys, r.keys, rtol=0, atol=0)
                        torch.testing.assert_close(l.values, r.values, rtol=0, atol=0)
                    for cache in (a, b):
                        excess = cache.get_seq_length() - keep
                        if excess:
                            cache.crop(-excess)
                        self.assertEqual(cache.get_seq_length(), keep)


if __name__ == "__main__":
    unittest.main()
