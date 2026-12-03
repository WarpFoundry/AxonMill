import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


@unittest.skipUnless(importlib.util.find_spec("transformers"), "requires the optional model worker")
class QwenMTPTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("runtime"), "requires the MuxRT cooperative worker")
    def test_multiround_turn_owns_borrowed_verifier_outputs_before_yield(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        import torch
        from axonmill.runtime.qwen35_mtp import Decoder

        decoder = object.__new__(Decoder)
        decoder.rounds, decoder.slice_ms = 3, 1000
        decoder.verifier_output_scope = "turn"
        ids = torch.zeros((1, 2), dtype=torch.long)
        features = torch.zeros((1, 2, 4))
        state = SimpleNamespace(draft_cache=True, generated=[1], steps=0, task="chat")

        def advance(s, borrow=False):
            self.assertTrue(borrow)
            s.steps += 1
            ids.fill_(s.steps)
            features.fill_(s.steps)
            s.shifted, s.verified_hidden = ids, features
            s.anchor = ids[:, -1:]
            s.borrowed_verification = True
            return {"phase": "decode", "work": {"unit": "tokens", "count": 1}}

        decoder._step_once = advance
        decoder.own_verification = Mock(wraps=Decoder.own_verification)
        result = decoder.step_with_budget(state, 1000)
        self.assertEqual(result["work"]["count"], 3)
        decoder.own_verification.assert_called_once_with(state)
        ids.fill_(91)
        features.fill_(92)
        self.assertFalse(state.borrowed_verification)
        self.assertEqual(state.shifted.tolist(), [[3, 3]])
        self.assertEqual(state.anchor.item(), 3)
        torch.testing.assert_close(state.verified_hidden, torch.full_like(features, 3))

    def test_sharded_native_head_preserves_prefix_cache_and_shared_vocabulary(self):
        import torch
        from safetensors.torch import save_file
        from transformers.cache_utils import DynamicCache
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
        from axonmill.runtime.qwen35_mtp import MTPHead

        torch.manual_seed(42)
        config = Qwen3_5TextConfig(vocab_size=48, hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=1, layer_types=["full_attention"],
                                   num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                                   mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False,
                                   rope_parameters={"rope_type": "default", "rope_theta": 10000,
                                                    "mrope_section": [2, 2, 4]})
        config._attn_implementation = "sdpa"
        body = Qwen3_5TextModel(config).eval()
        original = MTPHead(body).eval()
        data = {"mtp." + name: value for name, value in original.state_dict().items()}
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            save_file({"mtp.fc.weight": data.pop("mtp.fc.weight")}, directory / "one.safetensors")
            save_file({**data, "unrelated.weight": torch.ones(1)}, directory / "two.safetensors")
            head = MTPHead.from_checkpoint(body, directory)
            self.assertEqual(set(head.state_dict()), set(original.state_dict()))
            ids, hidden = torch.tensor([[1, 4, 2]]), torch.randn(1, 3, 32)
            with torch.inference_mode():
                first = DynamicCache(config=head.config)
                whole = head(body, hidden, ids, first)
                second = DynamicCache(config=head.config)
                head(body, hidden[:, :2], ids[:, :2], second)
                result = head(body, hidden[:, 2:], ids[:, 2:], second)
                torch.testing.assert_close(result, whole, atol=2e-5, rtol=2e-5)
                second.crop(2)
                result = head(body, hidden[:, 2:], ids[:, 2:], second)
                torch.testing.assert_close(result, whole, atol=2e-5, rtol=2e-5)
            (directory / "one.safetensors").unlink()
            with self.assertRaisesRegex(RuntimeError, "fc.weight"):
                MTPHead.from_checkpoint(body, directory)
        config.mtp_num_hidden_layers = 0
        with self.assertRaisesRegex(ValueError, "MTP checkpoint"):
            MTPHead(body)

    def test_resident_draft_switch_materializes_only_the_confirmed_prefix(self):
        from types import SimpleNamespace
        import torch
        from axonmill.runtime.draft_chain_graph import DraftGraphs

        class Cursor:
            graph_length = None

            def __init__(self, token):
                self.layers = [SimpleNamespace(keys=torch.full((1, 1, 2, 1), token),
                                               values=torch.full((1, 1, 2, 1), -token))]

            def get_seq_length(self):
                return self.graph_length if self.graph_length is not None else self.layers[0].keys.shape[2]

        graph = DraftGraphs(None, None, None, 2, 12)
        first, second = Cursor(1), Cursor(9)
        graph._activate(first)
        graph.slot.keys[:, :, 2:6] = 3
        graph.slot.values[:, :, 2:6] = -3
        graph.length = first.graph_length = 4
        graph._activate(second)
        self.assertEqual(first.layers[0].keys.flatten().tolist(), [1, 1, 3, 3])
        self.assertEqual(first.layers[0].values.flatten().tolist(), [-1, -1, -3, -3])
        self.assertIsNone(first.graph_length)
        graph.slot.keys[:, :, 2:5] = 8
        graph.length = second.graph_length = 3
        graph._activate(first)
        self.assertEqual(second.layers[0].keys.flatten().tolist(), [9, 9, 8])
        self.assertEqual(graph.slot.keys[:, :, :4].flatten().tolist(), [1, 1, 3, 3])

    def test_fixed_draft_chain_matches_eager_proposals_and_confirmed_keys(self):
        import torch
        from transformers.cache_utils import DynamicCache
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
        from axonmill.runtime.qwen35_mtp import MTPHead
        from axonmill.runtime.qwen35_mtp_graph import DraftGraphs

        torch.manual_seed(13)
        config = Qwen3_5TextConfig(vocab_size=48, hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=1, layer_types=["full_attention"],
                                   num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                                   mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False,
                                   rope_parameters={"rope_type": "default", "rope_theta": 10000,
                                                    "mrope_section": [2, 2, 4]})
        config._attn_implementation = "sdpa"
        body = Qwen3_5TextModel(config).eval()
        head = MTPHead(body).eval()
        vocab = torch.nn.Linear(32, 48, bias=False)
        draft = DraftGraphs(head, body, vocab, 2, 32)
        eager = DynamicCache(config=head.config)
        cached = DynamicCache(config=head.config)
        with torch.inference_mode():
            hidden, shifted = torch.randn(1, 3, 32), torch.tensor([[1, 4, 2]])
            for cache in [eager, cached]:
                head(body, hidden, shifted, cache)
            for count in [1, 3, 2]:
                hidden = torch.randn(1, count, 32)
                shifted = torch.randint(0, 48, (1, count))
                first_hidden = head(body, hidden, shifted, eager)
                confirmed = eager.get_seq_length()
                first = vocab(first_hidden).argmax(-1)
                second = vocab(head(body, first_hidden, first, eager)).argmax(-1)
                eager.crop(confirmed)
                cursor = cached.get_seq_length()
                draft._activate(cached)
                proposed = shifted.new_empty((1, 2))
                draft._record(hidden, shifted, torch.tensor(cursor), proposed, torch.arange(count))
                torch.testing.assert_close(proposed, torch.cat([first, second], dim=1))
                draft.length = cursor + count
                cached.update(draft.slot.keys[:, :, cursor:draft.length],
                              draft.slot.values[:, :, cursor:draft.length], 0)
                torch.testing.assert_close(cached.layers[0].keys, eager.layers[0].keys)
