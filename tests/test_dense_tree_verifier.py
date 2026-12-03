"""Compare every branch and its committed KV with independent linear target forwards."""
import unittest


class TreeVerification(unittest.TestCase):
    def test_sibling_rotary_mask_hidden_and_compacted_kv(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM, DynamicCache
        from axonmill.runtime.dense_tree_verifier import DenseTreeVerifier

        torch.manual_seed(1834)
        cfg = Qwen3Config(vocab_size=64, hidden_size=32, num_hidden_layers=3, intermediate_size=48,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=8, attn_implementation="sdpa")
        model = Qwen3ForCausalLM(cfg).eval()
        parents = (-1, 0, 1, 2, 0, 1, 2)
        engine = DenseTreeVerifier(model, (0,), 48, parents)
        session = engine.open()
        graph = engine.graph
        prefix = [2, 4, 5, 7]
        ids = torch.tensor([[17, 21, 3, 35, 30, 14, 41]])
        with torch.inference_mode():
            model(torch.tensor([prefix]), past_key_values=session.cache, use_cache=True)
            engine.activate(session.cache)
            graph._configure(session.cache, ids, 48)
            graph._activate(session.cache)
            graph.inputs.copy_(ids)
            graph.offset.fill_(len(prefix))
            hidden, choices, (tap,) = graph._forward()
            for node in range(len(parents)):
                path = [node]
                while parents[path[-1]] >= 0:
                    path.append(parents[path[-1]])
                linear = prefix + ids[0, list(reversed(path))].tolist()
                result = model(torch.tensor([linear]), output_hidden_states=True)
                self.assertEqual(choices[0, node].item(), result.logits[0, -1].argmax().item())
                torch.testing.assert_close(hidden[0, node], result.hidden_states[-1][0, -1], rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(tap[0, node], result.hidden_states[1][0, -1], rtol=1e-4, atol=1e-5)
            path = [0, 1, 5]
            session.commit_tree(path)
            engine.materialize(session.cache)
            linear_cache = DynamicCache(config=cfg)
            model(torch.tensor([prefix + ids[0, path].tolist()]), past_key_values=linear_cache, use_cache=True)
            for actual, expected in zip(session.cache.layers, linear_cache.layers, strict=True):
                torch.testing.assert_close(actual.keys, expected.keys, rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(actual.values, expected.values, rtol=1e-4, atol=1e-5)
        session.close()
