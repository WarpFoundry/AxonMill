"""Exercise dense verifier ownership and logical rollback independently of CUDA capture."""
import unittest
from types import SimpleNamespace


class DenseOwnership(unittest.TestCase):
    def test_switch_saves_only_accepted_prefix(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from axonmill.runtime.dense_verifier import DenseVerifier
        config = Qwen3Config(vocab_size=20, hidden_size=16, num_hidden_layers=2, intermediate_size=32,
                             num_attention_heads=2, num_key_value_heads=1, head_dim=8)
        model = Qwen3ForCausalLM(config).eval()
        verifier = DenseVerifier(model, (0,), 16)
        a, b = verifier.open(), verifier.open()
        prompt = torch.tensor([[1, 2, 3]])
        with torch.no_grad():
            model(prompt, past_key_values=a.cache, use_cache=True)
            model(prompt, past_key_values=b.cache, use_cache=True)
        verifier.activate(a.cache)
        verifier.graph.static = SimpleNamespace(layers=[])
        for layer in a.cache.layers:
            prefix = layer.keys
            backing = torch.cat([prefix, torch.ones_like(prefix), torch.zeros_like(prefix)], dim=-2)
            verifier.graph.static.layers.append(SimpleNamespace(keys=backing, values=backing.clone()))
        a.commit(2, 4)
        self.assertEqual(a.cache.get_seq_length(), 5)
        verifier.activate(b.cache)
        self.assertEqual(a.cache.get_seq_length(), 5)
        self.assertIsNone(a.cache.graph_length)
        self.assertEqual(a.cache.layers[0].keys.shape[-2], 5)
        verifier.graph.static.layers[0].keys.zero_()
        self.assertEqual(a.cache.layers[0].keys[0, 0, -1, 0].item(), 1)
        b.close()
        self.assertIsNone(verifier.owner)


if __name__ == '__main__':
    unittest.main()
