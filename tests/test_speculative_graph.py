import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("transformers") and importlib.util.find_spec("triton"),
                     "requires the optional CUDA model worker")
class SpeculativeGraphTest(unittest.TestCase):
    def test_interleaved_commits_restore_attention_and_recurrence(self):
        self.run_interleaved(False)

    def test_resident_state_survives_switch_and_eager_tail(self):
        self.run_interleaved(True)

    def run_interleaved(self, resident):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA device unavailable")
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
        from axonmill.runtime import speculative_gdn
        from axonmill.runtime.dense_verifier import CursorCache
        from axonmill.runtime.hybrid_verifier import ResidentHybridGraph
        from axonmill.runtime.speculative_graph import TargetGraph

        torch.manual_seed(11)
        config = Qwen3_5TextConfig(vocab_size=64, hidden_size=64, intermediate_size=128,
                                   num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
                                   linear_num_key_heads=2, linear_num_value_heads=2,
                                   linear_key_head_dim=16, linear_value_head_dim=16,
                                   num_attention_heads=2, num_key_value_heads=1, head_dim=32,
                                   rope_parameters={"rope_type": "default", "rope_theta": 10000,
                                                    "mrope_section": [2, 1, 1]})
        config._attn_implementation = "sdpa"
        model = Qwen3_5ForCausalLM(config).to(device="cuda", dtype=torch.bfloat16).eval()
        body = model.model
        speculative_gdn.install(model, strategy="snapshots" if resident else "compact")
        graph = ResidentHybridGraph(body, model.lm_head, tap_layers=[0]) if resident else TargetGraph(body, model.lm_head, tap_layers=[0])

        def prompt(values):
            return torch.tensor([values], device="cuda")

        with torch.inference_mode():
            sessions = []
            for row in ([1, 3, 5], [9, 2, 8, 4]):
                eager = body(input_ids=prompt(row), use_cache=True)
                captured = body(input_ids=prompt(row), use_cache=True, past_key_values=CursorCache(config=config))
                sessions.append((eager.past_key_values, captured.past_key_values))
            for i, count in ((0, 1), (1, 2), (0, 2), (1, 1)):
                eager, cache = sessions[i]
                block = prompt([13+i, 20-i, 27+i])
                speculative_gdn.begin_block(eager)
                forward = body(input_ids=block, past_key_values=eager, use_cache=True, output_hidden_states=True)
                reference = forward.last_hidden_state
                hidden, tokens, taps = graph.verify(cache, block, 32)
                torch.testing.assert_close(taps[0], forward.hidden_states[1], atol=.035, rtol=.035)
                torch.testing.assert_close(hidden, reference, atol=.035, rtol=.035)
                self.assertTrue(torch.equal(tokens, model.lm_head(reference).argmax(dim=-1)))
                graph.commit(cache, count)
                speculative_gdn.commit_block(eager, count)
                self.assertEqual(cache.get_seq_length(), eager.get_seq_length())
            if resident:
                for eager, cache in sessions:
                    graph.release(cache)
                    ids = prompt([19])
                    expected = body(input_ids=ids, past_key_values=eager, use_cache=True).last_hidden_state
                    actual = body(input_ids=ids, past_key_values=cache, use_cache=True).last_hidden_state
                    torch.testing.assert_close(actual, expected, atol=.035, rtol=.035)
