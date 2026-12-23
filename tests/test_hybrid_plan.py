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


def tiny(groups=1, *, rotary_fraction=0.5, taps=4):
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
    packed = 64 + 32 * groups
    m.conv1d = nn.Conv1d(packed, packed, taps, groups=packed, bias=False)
    m.in_proj_qkv = nn.Linear(32, packed, bias=False)
    m.in_proj_a = nn.Linear(32, groups, bias=False)
    m.in_proj_b = nn.Linear(32, groups, bias=False)
    m.in_proj_z = nn.Linear(32, 32 * groups, bias=False)
    m.out_proj = nn.Linear(32 * groups, 32, bias=False)
    m.norm = nn.RMSNorm(32)
    m.A_log = nn.Parameter(torch.zeros(groups))
    m.dt_bias = nn.Parameter(torch.zeros(groups))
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
                          hidden_act="silu", linear_num_key_heads=1, linear_num_value_heads=groups,
                          rope_parameters=dict(rope_type="default", rope_theta=10000, partial_rotary_factor=rotary_fraction),
                          rms_norm_eps=1e-6, head_dim=32, linear_key_head_dim=32)
    return Hybrid(SimpleNamespace(model=body, lm_head=body.embed_tokens, config=cfg)).eval()


class PlanTests(unittest.TestCase):
    def test_residual_replay(self):
        from axonmill.compilers.residual_replay import ResidualReplay
        from axonmill.compilers.hybrid_export import unit_rms
        graph, weights = from_export(self.program)
        plan = lower(graph, weights)
        replay = ResidualReplay(self.program, plan, weights)
        x = torch.randn(16, 32, dtype=torch.bfloat16)
        name = plan["norm"]
        y = unit_rms(x, weights[name], plan["dimensions"]["rms_norm_eps"])
        logits = nn.functional.linear(y, weights[plan["embedding"]])[-1].float()
        prediction = replay(name, x)
        self.assertEqual(prediction["token"], int(logits.argmax()))
        self.assertAlmostEqual(prediction["logprob"], float(logits.log_softmax(0).max()))
        for bad in (x[:-1], x[:, 1:], x.float(), x * float("nan")):
            with self.assertRaises(ValueError):
                replay(name, bad)
        with self.assertRaisesRegex(ValueError, "different parameter"):
            ResidualReplay(self.program, plan, {**weights, name: weights[name] + 1})
        with self.assertRaisesRegex(ValueError, "different graph"):
            ResidualReplay(self.program, {}, weights)

    @classmethod
    def setUpClass(cls):
        cls.program = torch.export.export(tiny(), (torch.arange(16),))

    def test_grouped_filter_matches_explicit_heads(self):
        from axonmill.compilers.hybrid_export import delta_filter
        # Two distinct key heads. Each serves three adjacent value heads.
        key, heads, rows = 32, 6, 17
        def sample(*shape):
            return torch.randn(*shape, dtype=torch.bfloat16)
        packed = sample(rows, 4 * key + heads * 16)
        kernel = sample(packed.size(1), 1, 4)
        args = (sample(rows, heads * 16), sample(rows, heads), sample(rows, heads))
        tail = (sample(heads), torch.randn(heads), torch.ones(16), key, 1e-6)
        order = torch.cat([torch.arange(4 * key).view(4, key).repeat_interleave(3, 0).flatten(),
                           torch.arange(4 * key, packed.size(1))])
        actual = delta_filter(packed, *args, kernel, *tail)
        expanded = delta_filter(packed[:, order], *args, kernel[order], *tail)
        self.assertTrue(torch.equal(actual, expanded))

    def test_grouped_delta(self):
        for groups in (2, 3):
            model = tiny(groups)
            ids = torch.arange(16)
            with torch.no_grad():
                self.assertTrue(torch.isfinite(model(ids)).all())
            ep = torch.export.export(model, (ids,))
            graph, weights = from_export(ep)
            plan = lower(graph, weights)
            self.assertEqual(plan["dimensions"]["linear_num_key_heads"], 1)
            self.assertEqual(plan["dimensions"]["linear_num_value_heads"], groups)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "decoder.onnx"
                write_onnx(ep, path)
                self.assertEqual(lower(*read_graph(path)), plan)
            name = plan["blocks"][0]["qkv"]
            weights[name] = weights[name][:-1]
            with self.assertRaisesRegex(ValueError, "grouped delta"):
                lower(graph, weights)

    def test_activation_contract(self):
        from onnx import TensorProto as T

        rows = torch.export.Dim("tokens", min=1, max=1024)
        ep = torch.export.export(tiny(groups=2), (torch.arange(16),), dynamic_shapes=({0: rows},))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            torch.export.save(ep, root/"decoder.pt2")
            write_onnx(ep, root/"decoder.onnx")
            for ext in ("pt2", "onnx"):
                model, weights = read_graph(root/f"decoder.{ext}")
                graph = model.graph
                expected = lower(model, weights)
                info = {v.name: v.type.tensor_type for v in graph.value_info}
                self.assertEqual(set(info), {n.output[0] for n in graph.node} - {graph.output[0].name})
                for node in graph.node:
                    if node.op_type not in ("DeltaFilter", "GatedGQA", "Add", "Swish"):
                        continue
                    tensor = info[node.output[0]]
                    self.assertEqual(tensor.shape.dim[0].dim_param, "tokens")
                    tensor.elem_type = T.FLOAT
                    with self.assertRaisesRegex(ValueError, "activation declaration"):
                        lower(model, weights)
                    tensor.elem_type = T.BFLOAT16
                    tensor.shape.dim[1].dim_value += 1
                    with self.assertRaisesRegex(ValueError, "activation declaration"):
                        lower(model, weights)
                    tensor.shape.dim[1].dim_value -= 1
                graph.value_info.add().CopyFrom(graph.value_info[0])
                with self.assertRaisesRegex(ValueError, "activation declaration"):
                    lower(model, weights)
                del graph.value_info[-1]
                graph.value_info[0].type.tensor_type.shape.dim[0].dim_value = 16
                with self.assertRaisesRegex(ValueError, "activation declaration"):
                    lower(model, weights)
                del graph.value_info[:]
                self.assertEqual(lower(model, weights), expected)

    def test_reject_wide_activation_before_export(self):
        ep = torch.export.export(tiny(), (torch.arange(16),))
        node = next(n for n in ep.graph.nodes if n.target == torch.ops.aten.silu.default)
        node.meta["val"] = torch.empty(16, 64, dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "invalid activation"):
            from_export(ep)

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

    def test_projection_schedules_cover_each_stage_once(self):
        from itertools import product
        from axonmill.compilers.tail_policy import PREFILL_TAILS
        from axonmill.compilers.hybrid_plan import configure_tails
        modes = ("scalar", "matrix", "ffn-matrix", "mixer-matrix")
        schedules = []
        for policy in PREFILL_TAILS:
            plan = {"blocks": [{"kind": k} for k in ("gqa", "delta", "gqa")]}
            configure_tails(plan, policy)
            a, b, c = [block["prefill_tail"] for block in plan["blocks"]]
            self.assertEqual(a, c)
            schedules.append((b, a))
        self.assertCountEqual(schedules, product(modes, repeat=2))

    def test_projection_policy(self):
        import json
        from unittest.mock import patch
        from axonmill.compilers.hybrid_bundle import build
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "tokenizer.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "prefill tail policy"):
                build(root, root/"bad", 16, prefill_tail="unknown")
            with patch("axonmill.compilers.hybrid_bundle.capture", return_value=self.program):
                default = build(root, root/"old", 16)
                self.assertNotIn("execution", default)
                rounded_pair = build(root, root/"rounded", 16, paired=True, graph_rounding=True)
                self.assertEqual(rounded_pair["execution"], dict(prefill_tail=None, rounding="graph"))
                single = build(root, root/"single-round", 16, graph_rounding=True, prefill_tail="mixer-matrix")
                self.assertEqual(single["execution"], dict(prefill_tail="mixer-matrix", rounding="graph"))
                pair = build(root, root/"same-round", 16, paired=True, graph_rounding=True, prefill_tail="mixer-matrix")
                self.assertEqual(single["execution"], pair["execution"])
                self.assertEqual(single["checkpoint"], pair["checkpoints"]["pt2"])
                build(root, root/"pair", 16, paired=True, prefill_tail="delta-matrix")
                report = build(root, root/"mixed", 16, paired=True, prefill_tail="delta=ffn-matrix,gqa=mixer-matrix")
                self.assertEqual(report["execution"], dict(prefill_tail="delta=ffn-matrix,gqa=mixer-matrix", rounding="native"))
                for mode in ("ffn-matrix", "mixer-matrix"):
                    build(root, root/mode, 16, paired=True, prefill_tail=mode)
                one = build(root, root/"one", 16, prefill_tail="gqa-matrix")
                self.assertEqual(one["execution"], dict(prefill_tail="gqa-matrix", rounding="native"))
            torch.export.save(self.program, root/"decoder.pt2")
            for mode in ("matrix", "scalar"):
                compile_graph(root/"decoder.pt2", root/"tokenizer.json", root/mode, prefill_tail=mode)
            original = json.loads((root/"old/config.json").read_text())
            compile_graph(root/"decoder.pt2", root/"tokenizer.json", root/"compiled-round", graph_rounding=True)
            for path in ("rounded/pt2", "rounded/onnx", "compiled-round", "single-round"):
                rounded = json.loads((root/path/"config.json").read_text())
                for block in rounded["blocks"]:
                    self.assertEqual(block.pop("rounding"), "graph")
                    if path == "single-round":
                        self.assertEqual(block.pop("prefill_tail"), "mixer-matrix")
                self.assertEqual(rounded, original)
            for path, modes in (
                    *((mode+"/"+kind, [mode]*2) for mode in ("ffn-matrix", "mixer-matrix")
                      for kind in ("pt2", "onnx")),
                    ("mixed/pt2", ["ffn-matrix", "mixer-matrix"]),
                    ("mixed/onnx", ["ffn-matrix", "mixer-matrix"]),
                    ("pair/pt2", ["matrix", "scalar"]), ("pair/onnx", ["matrix", "scalar"]),
                    ("one", ["scalar", "matrix"]), ("matrix", ["matrix"]*2), ("scalar", ["scalar"]*2)):
                plan = json.loads((root/path/"config.json").read_text())
                self.assertEqual([b.pop("prefill_tail") for b in plan["blocks"]], modes)
                self.assertEqual(plan, original)
                self.assertEqual((root/path/"model.safetensors").read_bytes(),
                                 (root/"old/model.safetensors").read_bytes())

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

    def test_paired_bundle(self):
        from unittest.mock import patch
        from axonmill.compilers.hybrid_bundle import build
        from axonmill.compilers.artifacts import sha
        from safetensors.torch import save_file

        def save_after_release(weights, path):
            self.assertFalse((path.parents[2] / "decoder.pt2").exists())
            save_file(weights, path)

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "tokenizer.json").write_text("{}")
            output = root / "pair"
            with patch("axonmill.compilers.hybrid_bundle.capture", return_value=self.program), \
                    patch("axonmill.compilers.hybrid_bundle.save_file", side_effect=save_after_release):
                report = build(root, output, 16, paired=True)
            self.assertEqual(set(output.iterdir()), {output / "pt2", output / "onnx"})
            for kind in ("pt2", "onnx"):
                checkpoint = {p.name: sha(p) for p in (output / kind).iterdir()}
                self.assertEqual(checkpoint, report["checkpoints"]["pt2"])
                self.assertEqual(checkpoint, report["checkpoints"]["onnx"])
                self.assertEqual(set(checkpoint), {"config.json", "model.safetensors", "tokenizer.json"})
            self.assertFalse((output / "pt2/model.safetensors").samefile(output / "onnx/model.safetensors"))
            self.assertEqual(set(root.iterdir()), {output, root / "tokenizer.json"})
            with self.assertRaisesRegex(ValueError, "destination exists"):
                build(root, output, 16, paired=True)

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
            with patch("axonmill.compilers.hybrid_bundle.capture", return_value=self.program), \
                    patch("axonmill.compilers.hybrid_bundle.write_onnx", side_effect=corrupt), \
                    self.assertRaisesRegex(ValueError, "different lowered checkpoints"):
                build(root, root / "pair", 16, paired=True)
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

    def test_storage_contract_both_formats(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            torch.export.save(self.program, root/"decoder.pt2")
            write_onnx(self.program, root/"decoder.onnx")
            for ext in ("pt2", "onnx"):
                graph, weights = read_graph(root/f"decoder.{ext}")
                delta, attention = lower(graph, weights)["blocks"]
                for block, role, mutate in (
                        (delta, "rate", lambda x: x.bfloat16()),
                        (delta, "scale", lambda x: x.bfloat16()),
                        (delta, "bias", lambda x: x.float()),
                        (delta, "filter", lambda x: x.squeeze(1)),
                        (delta, "qkv", lambda x: x[:-1]),
                        (attention, "q", lambda x: x[:-1]),
                        (attention, "k", lambda x: x[:-1]),
                        (attention, "v", lambda x: x[:, :-1]),
                        (attention, "kn", lambda x: x[:-1]),
                        (attention, "up", lambda x: x.T)):
                    with self.subTest(format=ext, role=role):
                        name = block[role]
                        with self.assertRaisesRegex(ValueError, "invalid"):
                            lower(graph, {**weights, name: mutate(weights[name])})

    def test_no_silent_rotary_truncation(self):
        for fraction in (0.51, 15/32, 0, 2, float("nan")):
            with self.subTest(fraction=fraction), self.assertRaisesRegex(ValueError, "rotary span"):
                tiny(rotary_fraction=fraction)
        self.assertEqual(tiny(rotary_fraction=1).span, 32)

    def test_native_limits(self):
        from axonmill.compilers.hybrid_plan import check_block_dimensions
        dims = lower(*from_export(self.program))["dimensions"]
        for name, invalid in (
                ("hidden_size", 33), ("intermediate_size", 65552),
                ("vocab_size", 1048577), ("num_attention_heads", 257),
                ("num_key_value_heads", 257), ("head_dim", 24),
                ("linear_key_head_dim", 48), ("linear_value_head_dim", 17),
                ("linear_num_key_heads", 257), ("linear_num_value_heads", 257)):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                check_block_dimensions({**dims, name: invalid})

    def test_native_geometry_both_formats(self):
        for taps in (1, 33):
            program = torch.export.export(tiny(taps=taps), (torch.arange(16),))
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                torch.export.save(program, root/"decoder.pt2")
                write_onnx(program, root/"decoder.onnx")
                for ext in ("pt2", "onnx"):
                    with self.subTest(taps=taps, format=ext):
                        graph, weights = read_graph(root/f"decoder.{ext}")
                        with self.assertRaisesRegex(ValueError, "linear_conv_kernel_dim"):
                            lower(graph, weights)

    def test_reject_nonfinite_rms(self):
        model, weights = from_export(self.program)
        for op in model.graph.node:
            for attr in op.attribute:
                if attr.name == "eps":
                    attr.f = float("inf")
        with self.assertRaisesRegex(ValueError, "invalid UnitRMS attributes"):
            lower(model, weights)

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

    def test_dependency_order(self):
        model, weights = from_export(self.program)
        expected = lower(model, weights)
        nodes = list(model.graph.node)
        # Reverse the independent projection groups. Schedule the up branch
        # before both the gate and its activation.
        for consumer in nodes:
            if consumer.op_type not in ("DeltaFilter", "GatedGQA", "Mul"):
                continue
            index = nodes.index(consumer)
            size = {"DeltaFilter": 4, "GatedGQA": 3, "Mul": 3}[consumer.op_type]
            group = nodes[index-size:index]
            if consumer.op_type == "Mul":
                group = [group[-1], *group[:-1]]
            else:
                group.reverse()
            nodes[index-size:index] = group
        del model.graph.node[:]
        model.graph.node.extend(nodes)
        self.assertEqual(lower(model, weights), expected)

    def test_invalid_dataflow(self):
        for kind in ("duplicate", "unreachable", "forward", "cycle", "unknown"):
            model, weights = from_export(self.program)
            nodes = model.graph.node
            if kind in ("duplicate", "unreachable"):
                added = nodes.add()
                added.CopyFrom(nodes[0])
                if kind == "unreachable":
                    added.output[0] = "unused"
            elif kind == "cycle":
                nodes[1].input[0] = nodes[1].output[0]
            else:
                nodes[1].input[0] = nodes[-1].output[0] if kind == "forward" else "missing"
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                lower(model, weights)

    def test_serialized_parallel_order(self):
        import onnx
        program = torch.export.export(tiny(), (torch.arange(16),))
        model, weights = from_export(program)
        expected = lower(model, weights)
        original = list(model.graph.node)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_onnx(program, root/"decoder.onnx")
            model = onnx.load(root/"decoder.onnx", load_external_data=False)
            nodes = list(model.graph.node)
            for index, node in enumerate(nodes):
                if node.op_type in ("DeltaFilter", "GatedGQA"):
                    count = 4 if node.op_type == "DeltaFilter" else 3
                    nodes[index-count:index] = nodes[index-count+1:index] + [nodes[index-count]]
            del model.graph.node[:]
            model.graph.node.extend(nodes)
            onnx.save(model, root/"decoder.onnx")

            custom = torch.ops.axonmill
            for node in list(program.graph.nodes):
                if node.target in (custom.delta_filter.default, custom.gated_gqa.default):
                    count = 4 if node.target == custom.delta_filter.default else 3
                    node.args[0].prepend(node.args[count-1])
            program.graph.lint()
            program.graph_module.recompile()
            program.validate()
            torch.export.save(program, root/"decoder.pt2")
            for ext in ("pt2", "onnx"):
                actual, params = read_graph(root/f"decoder.{ext}")
                self.assertNotEqual(list(actual.graph.node), original)
                self.assertEqual(lower(actual, params), expected)

    def test_deep_dependencies(self):
        from onnx import helper
        from axonmill.compilers.hybrid_plan import dependency_order
        nodes = [helper.make_node("Add", [str(i), "x"], [str(i+1)]) for i in range(3000)]
        graph = SimpleNamespace(node=nodes)
        self.assertEqual(dependency_order(graph, {"0", "x"}, "3000"), nodes)
