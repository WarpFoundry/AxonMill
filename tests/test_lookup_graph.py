"""Check cache ownership while requests change graph widths and reject candidates."""
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("transformers") and importlib.util.find_spec("triton"),
                     "requires the optional CUDA model worker")
class LookupGraphTest(unittest.TestCase):
    def test_interleaved_widths_restore_committed_dense_kv(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA device unavailable")
        from transformers import LlamaConfig, LlamaForCausalLM
        from axonmill.runtime.lookup_graph import verifier_factory
        torch.manual_seed(151)
        config = LlamaConfig(hidden_size=64, intermediate_size=112, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2, vocab_size=128)
        config._attn_implementation = "sdpa"
        model = LlamaForCausalLM(config).to(device="cuda", dtype=torch.float32).eval()
        factory = verifier_factory(model, 4, 32, natural_width=True)
        with torch.inference_mode():
            sessions = [factory(), factory()]
            committed = [[], []]
            rounds = [(0, [1, 3, 5], [], 0), (1, [8, 9], [], 0),
                      (0, [9], [10, 20, 30, 41], 3), (0, [12], [], 0),
                      (1, [11], [20, 15], 1), (0, [4], [9, 3], 0),
                      (1, [17], [11, 9, 2, 14], 4), (1, [8], [], 0)]
            for idx, pending, proposal, discard in rounds:
                tokens = pending + proposal
                expected = model(torch.tensor([committed[idx] + tokens], device="cuda"),
                                 use_cache=False).logits[0, -(len(proposal) + 1):].argmax(-1).tolist()
                self.assertEqual(sessions[idx].verify(pending, proposal), expected)
                sessions[idx].discard(discard)
                committed[idx].extend(tokens[:len(tokens) - discard])
            for session in sessions:
                session.close()


if __name__ == "__main__":
    unittest.main()
