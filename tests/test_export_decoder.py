import unittest

try:
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires the optional Torch and Transformers exporter")
class DecoderTest(unittest.TestCase):
    def test_adapter_keeps_reference_callable_and_shares_weights(self):
        from axonmill.compilers.export_decoder import Decoder

        config = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                             max_position_embeddings=32, attn_implementation="eager")
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(42)
            model = LlamaForCausalLM(config).bfloat16().eval()
            ids = torch.tensor([1, 5, 2, 12, 3, 6, 7, 4])
            gold = model(ids[None], use_cache=False).logits[0]
            original = list(model.modules())
            adapter = Decoder(model, len(ids)).eval()
            self.assertEqual(original, list(model.modules()))
            self.assertEqual({id(p) for p in model.parameters()}, {id(p) for p in adapter.parameters()})
            torch.testing.assert_close(model(ids[None], use_cache=False).logits[0], gold, rtol=0, atol=0)
            torch.testing.assert_close(adapter(ids), gold, rtol=0, atol=0)
            model.model.rotary_emb.rope_type = "dynamic"
            with self.assertRaisesRegex(ValueError, "RoPE"):
                Decoder(model, len(ids))
