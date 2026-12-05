import importlib.util
import unittest
from types import SimpleNamespace


@unittest.skipUnless(importlib.util.find_spec("transformers"), "requires the optional model worker")
class MaskedQueryGroupsTest(unittest.TestCase):
    def test_per_batch_masks_and_head_order(self):
        import torch
        from torch.nn import functional as F
        from axonmill.runtime.masked_query_groups import masked_query_attention

        generator = torch.Generator().manual_seed(228)
        def sample(heads, length):
            return torch.randn(2, heads, length, 8, generator=generator, dtype=torch.float64)

        q, k, v = sample(6, 4), sample(2, 11), sample(2, 11)
        bias = torch.zeros(2, 1, 4, 11, dtype=q.dtype)
        limit = torch.tensor([3, 5])[:, None] + torch.arange(4)
        bias.masked_fill_(torch.arange(11) > limit[:, None, :, None], float("-inf"))
        expected = F.scaled_dot_product_attention(q, k.repeat_interleave(3, dim=1), v.repeat_interleave(3, dim=1),
                                                  attn_mask=bias, scale=0.37)
        actual, _ = masked_query_attention(SimpleNamespace(training=False), q, k, v, bias, scaling=0.37)
        torch.testing.assert_close(actual, expected.transpose(1, 2), atol=1e-12, rtol=1e-12)

    def test_model_mask_builder_and_plain_prefill_are_preserved(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from axonmill.runtime.masked_query_groups import bind

        cfg = Qwen3Config(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=8)
        cfg._attn_implementation = "sdpa"
        torch.manual_seed(38)
        model = Qwen3ForCausalLM(cfg).eval()
        ids = torch.tensor([[3, 5, 9, 12], [0, 0, 6, 2]])
        with torch.inference_mode():
            before = model(ids, attention_mask=ids.ne(0)).logits
            bind(model)
            after = model(ids, attention_mask=ids.ne(0)).logits
            unpadded = model(ids[:1]).logits
        self.assertEqual(model.config._attn_implementation, "sdpa")
        torch.testing.assert_close(before, after)
        torch.testing.assert_close(before[:1], unpadded)

    def test_explicit_mask_is_expanded_once_per_forward(self):
        from unittest.mock import patch

        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from axonmill.runtime.masked_query_groups import bind_shared

        cfg = Qwen3Config(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=8)
        cfg._attn_implementation = "sdpa"
        torch.manual_seed(38)
        model = Qwen3ForCausalLM(cfg).eval()
        ids = torch.tensor([[3, 5, 9, 12]])
        causal = torch.ones(4, 4, dtype=torch.bool).triu(1)
        mask = torch.zeros(1, 1, 4, 4)

        def forward():
            return model(ids, attention_mask=mask, use_cache=False).logits

        repeats = []
        repeat = torch.Tensor.repeat

        def record(tensor, *dims):
            if tensor is mask:
                repeats.append(dims)
            return repeat(tensor, *dims)

        with torch.inference_mode():
            open_reference = forward()
            mask.masked_fill_(causal, float("-inf"))
            causal_reference = forward()
            bind_shared(model)
            with patch.object(torch.Tensor, "repeat", record):
                torch.testing.assert_close(forward(), causal_reference)
                mask.zero_()
                torch.testing.assert_close(forward(), open_reference)
        self.assertFalse(torch.equal(open_reference, causal_reference))
        self.assertEqual(repeats, [(1, 1, 2, 1)] * 2)

    def test_hybrid_binding_keeps_recurrent_layer_and_mask_builder(self):
        from axonmill.runtime.masked_query_groups import bind_hybrid

        config = SimpleNamespace(model_type="qwen3_5_text", _attn_implementation="sdpa",
                                 num_attention_heads=8, num_key_value_heads=2,
                                 layer_types=["linear_attention", "full_attention"])
        recurrent = SimpleNamespace(config=config)
        attention = SimpleNamespace(config=config)
        body = SimpleNamespace(config=config, layers=[recurrent, SimpleNamespace(self_attn=attention)])
        bind_hybrid(body)
        self.assertIs(recurrent.config, body.config)
        self.assertEqual(body.config._attn_implementation, "sdpa")
        self.assertEqual(attention.config._attn_implementation, "axonmill_masked_query_groups")
