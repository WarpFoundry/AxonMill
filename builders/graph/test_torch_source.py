"""Check Torch source bindings before either task lowers exported nodes."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from .spatial import from_torch
from .torch_source import weight_chunks
from .frontends import torch_graph


class Frozen(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("gain", torch.full((4, 8), 2., dtype=torch.bfloat16), persistent=False)
        self.bias = torch.full((4, 8), 3., dtype=torch.bfloat16)

    def forward(self, x):
        return x*self.gain + self.bias


class TorchSource(TestCase):
    def export(self, model, width=8):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name)/"graph.pt2"
        program = torch.export.export(model, (torch.ones(4, width, dtype=torch.bfloat16),))
        torch.export.save(program, path)
        return path

    def test_load_without_private_registrations(self):
        path = self.export(torch.nn.ReLU())
        with patch("torch.library.Library", side_effect=AssertionError("registered operator")):
            self.assertEqual(torch_graph(path).nodes[-1]["op"], "relu")
        with patch("torch.export.load", side_effect=RuntimeError("unresolved operator")):
            with self.assertRaisesRegex(ValueError, "migrate to standard ATen"):
                torch_graph(path)

    def test_spatial_metadata_reexport(self):
        import numpy as np
        from types import SimpleNamespace
        from .spatial import Ref
        graph = SimpleNamespace(dtype=np.float32, shapes={"sample": (1, 3), "code": (1, 8)},
                                finish=lambda output: output)

        def lower(meta, **kwargs):
            fx = torch.fx.Graph()
            code = fx.placeholder("code")
            check = fx.call_function(torch.ops.aten._assert_tensor_metadata.default, (code, *meta), kwargs)
            output = fx.output(code)
            nodes = [(code, None, torch.empty(1, 8)), (check, None, None), (output, None, None)]
            with patch(__package__+".spatial.torch_nodes", return_value=nodes):
                return from_torch(None, graph)

        self.assertEqual(lower([], dtype=torch.float32), Ref(1, 2))
        self.assertEqual(lower([None, None, torch.float32], layout=torch.strided), Ref(1, 2))
        for args in ([None, None, torch.float16], [[2, 4], None, torch.float32], [torch.float32]):
            with self.assertRaisesRegex(ValueError, "metadata"):
                lower(args)

    def test_transpose_and_softmax_attributes(self):
        class Transform(torch.nn.Module):
            def forward(self, x):
                return torch.softmax(x.transpose(-1, 0), dim=-1).t()

        graph = torch_graph(self.export(Transform()))
        self.assertEqual([n["op"] for n in graph.nodes], ["input", "transpose", "softmax", "transpose"])
        with self.assertRaisesRegex(ValueError, "last-axis softmax"):
            torch_graph(self.export(torch.nn.Softmax(dim=0)))

    def test_explicit_reduction_preserves_bf16_boundary(self):
        class Reduction(torch.nn.Module):
            def __init__(self, exponent=2):
                super().__init__()
                self.register_buffer("scale", torch.ones(8, dtype=torch.bfloat16))
                self.exponent = exponent

            def forward(self, x):
                cast = torch.ops.aten._to_copy.default
                rows = cast(x, dtype=torch.float32)
                power = rows.pow(self.exponent).mean(-1, keepdim=True)
                unit = rows * torch.rsqrt(power + 1e-5)
                return self.scale * cast(unit, dtype=torch.bfloat16)

        graph = torch_graph(self.export(Reduction()))
        self.assertEqual([n["op"] for n in graph.nodes], ["input", "rms"])
        with self.assertRaisesRegex(ValueError, "RMS square"):
            torch_graph(self.export(Reduction(3)))

    def test_standard_rms_rounding_and_groups(self):
        class Norm(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("scale", torch.ones(8, dtype=torch.bfloat16))
                self.register_buffer("head", torch.ones(4, dtype=torch.bfloat16))

            def forward(self, x):
                y = self.scale * torch.nn.functional.rms_norm(x, [8], None, 1e-5)
                rows = torch.nn.functional.rms_norm(y.reshape(-1, 4), [4], None, 1e-6)
                return (self.head * rows).reshape_as(y)

        graph = torch_graph(self.export(Norm()))
        self.assertEqual([n["op"] for n in graph.nodes], ["input", "rms", "rms"])
        self.assertNotIn("width", graph.nodes[1])
        self.assertEqual(graph.nodes[2]["width"], 4)
        self.assertEqual(graph.sources["n2"], "reshape_as")

    def test_reject_ambiguous_rms(self):
        class Invalid(torch.nn.Module):
            def __init__(self, mode):
                super().__init__()
                self.mode = mode
                self.register_buffer("scale", torch.ones(4, dtype=torch.bfloat16))

            def forward(self, x):
                w = self.scale if self.mode == "inline" else None
                rows = torch.nn.functional.rms_norm(x.reshape(-1, 4), [4], w, 1e-5)
                scaled = self.scale * rows
                if self.mode == "shared":
                    return (scaled + rows).reshape_as(x)
                return scaled.reshape_as(x + x if self.mode == "restore" else x)

        for mode in ("inline", "shared", "restore"):
            with self.subTest(mode=mode):
                path = self.export(Invalid(mode))
                with self.assertRaisesRegex(ValueError, "RMS"):
                    torch_graph(path)

    def test_chunks_preserve_layout_and_singleton_tail(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            w = torch.arange(35).reshape(5, 7).to(dtype)
            w[0, 0] = -0.
            for src in (w.t(), w[:, ::2], w[0, ::2], w[:, :1], w[0, :1].expand(7, 1),
                        w.unsqueeze(0).expand(3, 5, 7)):
                row = src[0].numel()*src.element_size()
                chunks = list(weight_chunks(src, row*2+1))
                self.assertTrue(all(len(c) <= row*2 for c in chunks))
                expected = src.clone(memory_format=torch.contiguous_format).view(torch.uint8).numpy().tobytes()
                self.assertEqual(b"".join(chunks), expected)

    def test_streamed_projection_uses_row_blocks(self):
        class Transposed(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("w", torch.arange(32*65537).reshape(32, -1).bfloat16().t())

            def forward(self, x):
                return torch.nn.functional.linear(x, self.w)

        model = Transposed()
        path = self.export(model, width=32)
        blocks = list(torch_graph(path)._chunks())
        self.assertEqual(list(map(len, blocks)), [4 << 20, 64])
        actual = b"".join(blocks)
        self.assertEqual(actual, model.w.contiguous().view(torch.uint8).numpy().tobytes())

    def test_lifted_bindings(self):
        model = Frozen()
        self.assertFalse(model.state_dict())
        graph = torch_graph(self.export(model))
        self.assertEqual([node["op"] for node in graph.nodes], ["input", "mul", "add"])
        expected = torch.cat([model.gain, model.bias]).view(torch.uint8).numpy().tobytes()
        self.assertEqual(b"".join(graph._chunks()), expected)

    def test_reject_multiple_outputs_before_task_lowering(self):
        class Pair(torch.nn.Module):
            def forward(self, x):
                return x, x+x

        path = self.export(Pair())
        for load in (torch_graph, lambda path: from_torch(path, None)):
            with self.assertRaisesRegex(ValueError, "one immutable output"):
                load(path)


class SpatialAttentionSource(TestCase):
    def test_only_unmasked_single_head_restored_to_query(self):
        import numpy as np
        from .spatial import Ref, SpatialGraph

        class Graph(SpatialGraph):
            dtype = np.float32
            shapes = dict.fromkeys(("q", "k", "v"), (1, 8, 3, 5))
            prefixes = ("",)

            def finish(self, output):
                self.output = output
                return self.nodes

        class Block(torch.nn.Module):
            def __init__(self, variant):
                super().__init__()
                self.variant = variant

            def forward(self, q, k, v):
                def head(x):
                    return x.flatten(2).transpose(1, 2).unsqueeze(1)
                options = {"scale": 0.25} if self.variant == "scale" else {}
                if self.variant == "causal":
                    options["is_causal"] = True
                if self.variant == "mask":
                    options["attn_mask"] = head(q) @ head(k).transpose(-2, -1)
                y = torch.nn.functional.scaled_dot_product_attention(head(q), head(k), head(v), **options)
                target = k if self.variant == "key" else q
                return y.squeeze(1).transpose(1, 2).reshape_as(target).contiguous()

        with TemporaryDirectory() as tmp:
            inputs = tuple(torch.randn(s) for s in Graph.shapes.values())
            for variant in ("plain", "key", "scale", "causal", "mask"):
                with self.subTest(variant=variant):
                    path = Path(tmp)/"block.pt2"
                    torch.export.save(torch.export.export(Block(variant), inputs), path)
                    g = Graph({})
                    if variant == "plain":
                        nodes = from_torch(path, g)
                        self.assertEqual(g.output, Ref(3, 4))
                        self.assertEqual(nodes[3:], [dict(op="attention", inputs=(0, 1, 2))])
                    else:
                        with self.assertRaisesRegex(ValueError, "unsupported"):
                            from_torch(path, g)
