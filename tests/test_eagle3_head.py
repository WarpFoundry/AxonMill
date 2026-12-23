"""EAGLE3 feature recursion, mapped draft tokens and accepted-prefix cache tests."""

import importlib.util
import unittest
from types import SimpleNamespace


@unittest.skipUnless(importlib.util.find_spec("transformers"), "requires optional model worker")
class EagleHeadTest(unittest.TestCase):
    def test_three_features_then_one_recurrent_feature(self):
        import torch
        from transformers import DynamicCache, LlamaConfig
        from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
        from axonmill.runtime.eagle3_head import Head
        from axonmill.runtime.draft_chain_graph import DraftGraphs

        torch.manual_seed(20)
        h = 32
        cfg = LlamaConfig(vocab_size=64, hidden_size=h, num_hidden_layers=1, intermediate_size=96,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=8)
        cfg.draft_vocab_size = 12
        cfg._attn_implementation = "sdpa"
        head = Head(cfg, h).eval()
        head.rotary = LlamaRotaryEmbedding(cfg)
        body = SimpleNamespace(embed_tokens=torch.nn.Embedding(64, h))
        mapping = torch.arange(12) * 3 + 2
        drafts = DraftGraphs(head, body, head.scores, 3, 32, token_map=mapping)
        a, b = DynamicCache(config=cfg), DynamicCache(config=cfg)
        with torch.inference_mode():
            for n in (4, 2, 1):
                target_features = torch.randn(1, n, 3*h)
                ids = torch.randint(0, 64, (1, n))
                previous = a.get_seq_length()
                h1 = head.prime(body, target_features, ids, a)
                head.prime(body, target_features, ids, b)
                kept = a.get_seq_length()
                guessed = []
                for i in range(3):
                    token = mapping[head.scores(h1).argmax(-1)]
                    guessed.append(token)
                    if i < 2:
                        h1 = head.prime(body, h1, token, a)
                a.crop(kept - a.get_seq_length())
                drafts._activate(b)
                actual = torch.empty((1, 3), dtype=torch.long)
                drafts._record(target_features, ids, torch.tensor(previous), actual, torch.arange(n))
                self.assertEqual(actual.tolist(), torch.cat(guessed, -1).tolist())
                torch.testing.assert_close(drafts.slot.keys[:, :, :kept], a.layers[0].keys)
                drafts.active = None
