import tempfile
import unittest
from pathlib import Path

try:
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires the optional Torch and Transformers exporter")
class DecoderTest(unittest.TestCase):
    def test_onnx_only_keeps_existing_torch_file(self):
        from axonmill.compilers.export_decoder import export
        from axonmill.compilers.check_standard_onnx import audit

        config = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                             max_position_embeddings=32, attn_implementation="eager")
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            source, dest = Path(tmp)/"input", Path(tmp)/"export"
            LlamaForCausalLM(config).bfloat16().save_pretrained(source)
            dest.mkdir()
            (dest/"decoder.pt2").write_bytes(b"other export")
            threads = torch.get_num_threads()
            try:
                export(source, dest, 8, external=True, onnx_only=True)
            finally:
                torch.set_num_threads(threads)
            self.assertEqual((dest/"decoder.pt2").read_bytes(), b"other export")
            self.assertEqual(len(audit(dest/"decoder.onnx")["external_sha256"]), 1)

    def test_grouped_query_and_key_scales(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from axonmill.compilers.export_decoder import Decoder

        config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, head_dim=8,
                             num_hidden_layers=1, num_attention_heads=8, num_key_value_heads=2,
                             max_position_embeddings=32, attn_implementation="eager")
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(42)
            model = Qwen3ForCausalLM(config).bfloat16().eval()
            attention = model.model.layers[0].self_attn
            attention.k_norm.weight.copy_(torch.arange(8)/8)
            ids = torch.arange(8)
            gold = model(ids[None], use_cache=False).logits[0]
            adapter = Decoder(model, len(ids)).eval()
            torch.testing.assert_close(adapter(ids), gold, rtol=0, atol=0)
            program = torch.export.export(adapter, (ids,))
            self.assertNotIn("muxrt.", str(program.graph))
            torch.testing.assert_close(program.module()(ids), gold, rtol=0, atol=0)
            del attention.q_norm
            with self.assertRaisesRegex(ValueError, "both query and key"):
                Decoder(model, len(ids))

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
            program = torch.export.export(adapter, (ids,))
            self.assertNotIn("muxrt.", str(program.graph))
            torch.testing.assert_close(program.module()(ids), gold, rtol=0, atol=0)
            model.model.rotary_emb.rope_type = "dynamic"
            with self.assertRaisesRegex(ValueError, "RoPE"):
                Decoder(model, len(ids))
