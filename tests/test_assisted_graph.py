import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers")
                     and importlib.util.find_spec("triton"), "requires optional CUDA model worker")
class AssistantGraph(unittest.TestCase):
    def test_interleaved_speculative_prefixes_match_full_replay(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        from axonmill.runtime.assisted_graph import runner_factory

        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        torch.manual_seed(289)
        config = LlamaConfig(hidden_size=64, intermediate_size=96, num_hidden_layers=2, vocab_size=48,
                             num_attention_heads=4, num_key_value_heads=2, attn_implementation="sdpa")
        model = LlamaForCausalLM(config).eval().to(device="cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            factory = runner_factory(model, 32)
            sessions = [factory(), factory()]
            history = [[], []]
            for i, keep, tokens in [(0, 0, [2, 9, 3]), (1, 0, [7, 4, 8, 3]),
                                    (0, 3, [11, 6]), (1, 3, [12, 5]), (0, 4, [17]), (0, 3, [8, 4])]:
                sessions[i].truncate(keep)
                history[i] = history[i][:keep] + tokens
                expected = model(torch.tensor([history[i]], device="cuda")).logits[:, -1:].argmax(-1)
                actual = sessions[i].next_token(torch.tensor([tokens], device="cuda"))
                self.assertTrue(torch.equal(expected, actual))
            for session in sessions:
                session.close()
