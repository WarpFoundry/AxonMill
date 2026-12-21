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
    def test_lifted_mask_fill_is_static_but_runtime_data_is_not(self):
        from axonmill.compilers.forward_graph import static_values

        class Mask(torch.nn.Module):
            def forward(self, data):
                fill = torch.tensor(0., dtype=torch.bfloat16)
                pos = torch.arange(4)
                mask = pos[None, :] <= pos[:, None]
                return torch.where(mask, fill, -1000.), torch.where(mask, data, -1000.)

        program = torch.export.export(Mask(), (torch.ones((4, 4), dtype=torch.bfloat16),))
        static, dynamic = next(n for n in program.graph.nodes if n.op == "output").args[0]
        values = static_values(program)
        self.assertTrue(torch.equal(values[static], torch.triu(torch.full((4, 4), -1000., dtype=torch.bfloat16), 1)))
        self.assertNotIn(dynamic, values)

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

    def test_sdpa_forward_and_rejected_semantics(self):
        from axonmill.compilers.export_decoder import Forward, export_forward
        from axonmill.compilers.forward_graph import lower

        config = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                             max_position_embeddings=32, attn_implementation="sdpa")
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            model = LlamaForCausalLM(config).bfloat16().eval()
            export_forward(model, Path(tmp), 8)
            self.assertTrue((Path(tmp)/"decoder.onnx").is_file())
            ids = torch.arange(7, -1, -1)
            replay = torch.export.load(Path(tmp)/"decoder.pt2").module()
            torch.testing.assert_close(replay(ids), Forward(model)(ids), rtol=0, atol=0)
            program = torch.export.export(Forward(model), (ids,))
            node = next(n for n in program.graph.nodes
                        if n.target == torch.ops.aten.scaled_dot_product_attention.default)
            node.args = (*node.args[:3], None, 0., True)
            torch.testing.assert_close(lower(program)(ids), replay(ids), rtol=0, atol=0)
            node.args = node.args[:3]
            with self.assertRaisesRegex(ValueError, "causal SDPA"):
                lower(program)
            node.kwargs = {"scale": 2.0}
            with self.assertRaisesRegex(ValueError, "SDPA attributes"):
                lower(program)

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
            # A malformed source fails in its own forward before normalization.
            with self.assertRaisesRegex(AttributeError, "q_norm"):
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
            single = Decoder(model, 1)
            torch.testing.assert_close(single(ids[:1]), model(ids[None, :1], use_cache=False).logits[0],
                                       rtol=0, atol=0)
            model.model.rotary_emb.rope_type = "dynamic"
            with self.assertRaisesRegex(ValueError, "RoPE"):
                Decoder(model, len(ids))

    def test_original_forward_preserves_an_extra_branch_without_family_selection(self):
        from types import SimpleNamespace
        from axonmill.compilers.export_decoder import Decoder

        class Branched(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(vocab_size=64, max_position_embeddings=32)
                cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                                  num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                                  max_position_embeddings=32, attn_implementation="eager")
                self.core = LlamaForCausalLM(cfg).model
                self.branch = torch.nn.Linear(32, 32, bias=False)
                self.readout = torch.nn.Linear(32, 64, bias=False)

            def forward(self, tokens, use_cache):
                h = self.core(tokens, use_cache=use_cache).last_hidden_state
                return SimpleNamespace(logits=self.readout(h + torch.nn.functional.silu(self.branch(h))))

        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(37)
            model = Branched().bfloat16().eval()
            captured = Decoder(model, 8)
            self.assertIs(captured.checkpoint.branch.weight, model.branch.weight)
            ids = torch.tensor([13, 2, 7, 5, 4, 9, 3, 11])
            torch.testing.assert_close(captured(ids), model(ids[None], False).logits[0], rtol=0, atol=0)
            model.core.layers[0].self_attn.scaling = 1.0
            with self.assertRaisesRegex(ValueError, "attention semantics"):
                Decoder(model, 8)
