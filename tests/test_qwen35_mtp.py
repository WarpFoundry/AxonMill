import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


@unittest.skipUnless(importlib.util.find_spec("transformers"), "requires the optional model worker")
class QwenMTPTest(unittest.TestCase):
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
