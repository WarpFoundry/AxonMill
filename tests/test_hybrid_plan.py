import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from axonmill.compilers.hybrid_export import Hybrid
from axonmill.compilers.hybrid_plan import compile_graph, from_export, lower, read_graph, write_onnx


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(32, 64, bias=False)
        self.up = nn.Linear(32, 64, bias=False)
        self.down = nn.Linear(64, 32, bias=False)

    def forward(self, x):
        return self.down(nn.functional.silu(self.gate(x)) * self.up(x))


def tiny():
    body = nn.Module()
    body.embed_tokens = nn.Embedding(64, 32)
    body.norm = nn.RMSNorm(32)
    delta, gqa = nn.Module(), nn.Module()
    body.layers = nn.ModuleList([delta, gqa])
    for layer in body.layers:
        layer.mlp = MLP()
        layer.input_layernorm = nn.RMSNorm(32)
        layer.post_attention_layernorm = nn.RMSNorm(32)
    m = delta.linear_attn = nn.Module()
    m.conv1d = nn.Conv1d(96, 96, 4, groups=96, bias=False)
    m.in_proj_qkv = nn.Linear(32, 96, bias=False)
    m.in_proj_a = nn.Linear(32, 1, bias=False)
    m.in_proj_b = nn.Linear(32, 1, bias=False)
    m.in_proj_z = nn.Linear(32, 32, bias=False)
    m.out_proj = nn.Linear(32, 32, bias=False)
    m.norm = nn.RMSNorm(32)
    m.A_log = nn.Parameter(torch.zeros(1))
    m.dt_bias = nn.Parameter(torch.zeros(1))
    a = gqa.self_attn = nn.Module()
    a.q_proj = nn.Linear(32, 64, bias=False)
    a.k_proj = nn.Linear(32, 32, bias=False)
    a.v_proj = nn.Linear(32, 32, bias=False)
    a.o_proj = nn.Linear(32, 32, bias=False)
    a.q_norm, a.k_norm = nn.RMSNorm(32), nn.RMSNorm(32)
    body.bfloat16()
    m.norm.float()
    m.A_log.data = m.A_log.data.float()
    cfg = SimpleNamespace(tie_word_embeddings=True, attn_output_gate=True, attention_bias=False,
                          hidden_act="silu", linear_num_key_heads=1, linear_num_value_heads=1,
                          rope_parameters=dict(rope_type="default", rope_theta=10000, partial_rotary_factor=0.5),
                          rms_norm_eps=1e-6, head_dim=32, linear_key_head_dim=32)
    return Hybrid(SimpleNamespace(model=body, lm_head=body.embed_tokens, config=cfg)).eval()


class PlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.program = torch.export.export(tiny(), (torch.arange(16),))

    def test_dynamic_token_bound(self):
        rows = torch.export.Dim("tokens", min=1, max=1024)
        ep = torch.export.export(tiny(), (torch.arange(16),), dynamic_shapes=({0: rows},))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            torch.export.save(ep, root/"decoder.pt2")
            write_onnx(ep, root/"decoder.onnx")
            for ext in ("pt2", "onnx"):
                graph, weights = read_graph(root/f"decoder.{ext}")
                plan = lower(graph, weights)
                self.assertEqual(plan["dimensions"]["max_position_embeddings"], 1024)
                graph.graph.output[0].type.tensor_type.shape.dim[0].dim_param = "other"
                with self.assertRaisesRegex(ValueError, "sequence axis"):
                    lower(graph, weights)

    def test_verified_bundle(self):
        from unittest.mock import patch
        from axonmill.compilers.hybrid_bundle import build
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "tokenizer.json").write_text("{}")
            output = root / "model"
            with patch("axonmill.compilers.hybrid_bundle.capture", return_value=self.program):
                report = build(root, output, 16)
            self.assertEqual(set(report["exports"]), {"decoder.pt2", "decoder.onnx"})
            self.assertEqual(set(report["checkpoint"]), {"model.safetensors", "config.json", "tokenizer.json"})
            self.assertEqual(set(root.iterdir()), {output, root / "tokenizer.json"})
            with self.assertRaisesRegex(ValueError, "destination exists"):
                build(root, output, 16)

    def test_reject_tensor_mismatch(self):
        from unittest.mock import patch
        from axonmill.compilers.hybrid_bundle import build

        def corrupt(ep, path):
            write_onnx(ep, path)
            with (path.parent / "model.safetensors").open("r+b") as f:
                f.seek(-1, 2)
                value = f.read(1)[0]
                f.seek(-1, 2)
                f.write(bytes([value ^ 1]))

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "tokenizer.json").write_text("{}")
            with patch("axonmill.compilers.hybrid_bundle.capture", return_value=self.program), \
                    patch("axonmill.compilers.hybrid_bundle.write_onnx", side_effect=corrupt), \
                    self.assertRaisesRegex(ValueError, "different tensor bytes"):
                build(root, root / "model", 16)
            self.assertEqual(set(root.iterdir()), {root / "tokenizer.json"})

    def test_pair(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            torch.export.save(self.program, root/"decoder.pt2")
            write_onnx(self.program, root/"decoder.onnx")
            (root/"tokenizer.json").write_text("{}")
            for kind in ("pt2", "onnx"):
                compile_graph(root/f"decoder.{kind}", root/"tokenizer.json", root/kind)
            for name in ("config.json", "model.safetensors"):
                self.assertEqual((root/"pt2"/name).read_bytes(), (root/"onnx"/name).read_bytes())

    def test_reject_wrong_residual(self):
        model, weights = from_export(self.program)
        add = next(n for n in model.graph.node if n.op_type == "Add")
        add.input[0] = add.input[1]
        with self.assertRaisesRegex(ValueError, "unexpected Add edge"):
            lower(model, weights)

    def test_reject_changed_external_offset(self):
        import onnx
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"decoder.onnx"
            write_onnx(self.program, path)
            model = onnx.load(path, load_external_data=False)
            model.graph.initializer[0].external_data[1].value = "0"
            onnx.save(model, path)
            with self.assertRaisesRegex(ValueError, "invalid external"):
                read_graph(path)

    def test_reject_unknown_attributes(self):
        model, weights = from_export(self.program)
        op = next(n for n in model.graph.node if n.op_type == "Gemm")
        op.attribute[0].i = 0
        with self.assertRaisesRegex(ValueError, "invalid Gemm"):
            lower(model, weights)
