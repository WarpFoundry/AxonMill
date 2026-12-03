"""Exercise the optional upstream draft ABI and packed KV, including a second cached block."""

import copy
import importlib.util
import unittest


class DFlashProjection(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_cached_draft(self):
        from axonmill.runtime.dflash_projection import bind
        self.compare_cached(bind)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_shared_context_kv_across_layers(self):
        from axonmill.runtime.dflash_context_projection import bind
        self.compare_cached(bind)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_shared_context_with_sliding_and_full_attention(self):
        from axonmill.runtime.dflash_context_projection import bind
        self.compare_cached(bind, window=8)

    def compare_cached(self, bind, window=None):
        try:
            import torch
            from transformers import DynamicCache, Qwen3Config
            from dflash.model import DFlashDraftModel
        except ImportError as exc:
            self.skipTest(str(exc))
        torch.manual_seed(18)
        torch.set_num_threads(1)
        config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_attention_heads=4,
                             num_key_value_heads=2, head_dim=8, num_hidden_layers=2,
                             num_target_layers=3, dflash_config={'target_layer_ids':[0,1]}, attn_implementation='sdpa')
        if window:
            config.sliding_window = window
            config.layer_types = ["sliding_attention", "full_attention"]
        for dtype in (torch.float32, torch.bfloat16):
            reference = DFlashDraftModel(config).to(dtype).eval()
            packed = copy.deepcopy(reference)
            self.assertEqual(bind(packed), 2)
            caches = [DynamicCache(config=config), DynamicCache(config=config)]
            if window:
                for kv in caches:
                    kv.activate_past_recording()
            with torch.inference_mode():
                for start, count in [(0, 5), (5, 2)]:
                    noise = torch.randn(1, 4, 32, dtype=dtype)
                    context = torch.randn(1, count, 64, dtype=dtype)
                    pos = torch.arange(start, start+count+4)[None]
                    out = [m(target_hidden=context, noise_embedding=noise, position_ids=pos, past_key_values=kv)
                           for m, kv in zip([reference, packed], caches)]
                    torch.testing.assert_close(*out)
                    for kv in caches:
                        kv.crop(-4)


if __name__ == '__main__':
    unittest.main()
