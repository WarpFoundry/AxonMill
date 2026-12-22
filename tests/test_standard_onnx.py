import tempfile
import unittest
from pathlib import Path

import onnx
import torch
from onnx.reference import ReferenceEvaluator

from axonmill.compilers.export_decoder import causal_gqa, rms, rotary
from axonmill.compilers.spatial import attention, capture
from axonmill.compilers.standard_onnx import Writer, external_chunks


class Matrix(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.ones(16, dtype=torch.bfloat16))
        angles = torch.arange(16).view(4, 4).float()/13
        self.register_buffer("cos", angles.cos().repeat(1, 2).bfloat16())
        self.register_buffer("sin", angles.sin().repeat(1, 2).bfloat16())

    def forward(self, x):
        y = rotary(rms(x, self.scale, 1e-5), self.cos, self.sin)
        return torch.nn.functional.silu(causal_gqa(y, y, y, 8))


class Spatial(torch.nn.Module):
    def forward(self, x):
        return attention(x, x, x)


class TestStandardOnnx(unittest.TestCase):
    def save(self, model, x):
        program = torch.export.export(model, (x,))
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/"test.onnx"
            Writer(program).save(dest)
            graph = onnx.load(dest)
        self.assertEqual([(v.domain, v.version) for v in graph.opset_import], [("", 23)])
        self.assertFalse(graph.functions)
        self.assertTrue(all(not n.domain for n in graph.graph.node))
        return graph

    def test_explicit_rounding_survives_default_attention_scale(self):
        model = self.save(Matrix(), torch.arange(64).view(4, 16).bfloat16())
        op, = [n for n in model.graph.node if n.op_type == "Attention"]
        self.assertEqual([(m.key, m.value) for m in op.metadata_props],
                         [("muxrt.attention.arithmetic", "bf16-steps")])

    def test_external_weights_are_relocatable_and_repeatable(self):
        from axonmill.compilers.check_standard_onnx import audit
        x = torch.arange(64).view(4, 16).bfloat16()
        program = torch.export.export(Matrix(), (x,))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"model"
            folder.mkdir()
            dest = folder/"test.onnx"
            Writer(program).save(dest, external=False)
            inline = onnx.load(dest)
            Writer(program).save(dest, external=True)
            first = audit(dest)
            self.assertEqual(len(first["external_sha256"]), 1)
            name, digest = next(iter(first["external_sha256"].items()))
            self.assertEqual(name, digest+".data")
            self.assertEqual((folder/name).stat().st_size, 96)
            Writer(program).save(dest, external=True)
            self.assertEqual(first, audit(dest))
            dest = folder.rename(Path(tmp)/"moved")/dest.name
            refs = onnx.load(dest, load_external_data=False).graph.initializer
            self.assertTrue(all(w.data_location == w.EXTERNAL and not w.raw_data for w in refs))
            actual = onnx.load(dest)
            self.assertEqual(list(inline.graph.node), list(actual.graph.node))
            self.assertEqual([w.raw_data for w in inline.graph.initializer],
                             [w.raw_data for w in actual.graph.initializer])

    def test_audit_rejects_changed_external_bytes_and_ranges(self):
        from axonmill.compilers.check_standard_onnx import audit
        program = torch.export.export(Matrix(), (torch.arange(64).view(4, 16).bfloat16(),))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.onnx"
            Writer(program).save(path, external=True)
            sidecar, = path.parent.glob("*.data")
            original = sidecar.read_bytes()
            sidecar.write_bytes(bytes(len(original)))
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                audit(path)
            sidecar.write_bytes(original + b"x")
            with self.assertRaisesRegex(ValueError, "size mismatch"):
                audit(path)
            sidecar.write_bytes(original)
            model = onnx.load(path, load_external_data=False)
            second = model.graph.initializer[1]
            next(e for e in second.external_data if e.key == "offset").value = "0"
            path.write_bytes(model.SerializeToString())
            with self.assertRaisesRegex(ValueError, "weight range"):
                audit(path)

    def test_spatial_uses_only_aten(self):
        x = torch.randn(1, 16, 3, 5)
        with tempfile.TemporaryDirectory() as tmp:
            program, run = capture(Spatial(), (x,), Path(tmp)/"spatial.pt2")
            torch.testing.assert_close(run(x), Spatial()(x))
        with self.assertRaisesRegex(ValueError, "expected ATen"):
            capture(Matrix(), (torch.randn(4, 16).bfloat16(),))
        calls = [str(n.target) for n in program.graph.nodes if n.op == "call_function"]
        self.assertTrue(all(name.startswith("aten.") for name in calls))
        self.assertEqual(calls.count("aten.scaled_dot_product_attention.default"), 1)
        graph = self.save(Spatial(), x)
        head, = [node for node in graph.graph.node if node.op_type == "Attention"]
        self.assertFalse(head.attribute)
        result, = ReferenceEvaluator(graph).run(None, {"x": x.numpy()})
        torch.testing.assert_close(torch.from_numpy(result), Spatial()(x), rtol=1e-4, atol=1e-4)

    def test_unsupported_attention_options(self):
        class Causal(torch.nn.Module):
            def forward(self, x):
                return torch.nn.functional.scaled_dot_product_attention(x, x, x, is_causal=True)

        with self.assertRaisesRegex(ValueError, "unsupported operation|unexpected options"):
            self.save(Causal(), torch.randn(1, 1, 8, 8))

    def test_spatial(self):
        sample = torch.randn(1, 256, 4, 4, generator=torch.Generator().manual_seed(5))
        model = Spatial()
        graph = self.save(model, sample)
        result, = ReferenceEvaluator(graph).run(None, {"x": sample.numpy()})
        torch.testing.assert_close(torch.from_numpy(result), model(sample), rtol=1e-4, atol=1e-4)

    def test_external_chunk_order_and_limit(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            x = torch.arange(120).reshape(2, 6, 10).to(dtype)
            for view in (x, x[0].t(), x.transpose(0, 2), x[:, :, ::2], x[0, 0, :1].expand(12, 5)):
                for limit in (8, 29, 100):
                    chunks = list(external_chunks(view, limit))
                    self.assertLessEqual(max(map(len, chunks)), limit)
                    expected = view.contiguous().view(torch.uint8).numpy().tobytes()
                    self.assertEqual(b"".join(chunks), expected)

    def test_fp16_spatial(self):
        x = torch.arange(128).view(1, 8, 4, 4).half()/128
        graph = self.save(Spatial(), x)
        for item in (*graph.graph.input, *graph.graph.output):
            self.assertEqual(item.type.tensor_type.elem_type, onnx.TensorProto.FLOAT16)
        out, = ReferenceEvaluator(graph).run(None, {"x": x.numpy()})
        torch.testing.assert_close(torch.from_numpy(out), Spatial()(x), atol=0.001, rtol=0)

    def test_matrix_attention_and_shared_head(self):
        class Decoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("table", torch.arange(28).view(7, 4).float()/32)

            def forward(self, x):
                w = self.table.transpose(-1, 0)
                rows = torch.relu(x @ self.table)
                scores = torch.softmax(rows @ rows.t(), -1)
                return torch.mm(scores @ rows, w)

        x = torch.arange(21).view(3, 7).float()/16
        model = Decoder()
        graph = self.save(model, x)
        self.assertEqual(len(graph.graph.initializer), 1)
        self.assertEqual([n.op_type for n in graph.graph.node],
                         ["Transpose", "MatMul", "Relu", "Transpose", "MatMul", "Softmax", "MatMul", "MatMul"])
        out, = ReferenceEvaluator(graph).run(None, {"x": x.numpy()})
        torch.testing.assert_close(torch.from_numpy(out), model(x))

    def test_rotary(self):
        x = torch.arange(64).view(4, 16).bfloat16()
        model = Matrix()
        graph = self.save(model, x)
        self.assertEqual([list(w.dims) for w in graph.graph.initializer], [[16], [1, 4, 4], [1, 4, 4]])
        model.cos[0, 4] = 3
        with self.assertRaisesRegex(ValueError, "split-half"):
            self.save(model, x)

    def test_reject_lossy_rotary_encoding(self):
        model = Matrix()
        model.sin[0, 4] = -0.
        x = torch.arange(64).view(4, 16).bfloat16()
        program = torch.export.export(model, (x,))
        with tempfile.TemporaryDirectory() as tmp:
            for external in (True, False):
                with self.assertRaisesRegex(ValueError, "split-half"):
                    Writer(program).save(Path(tmp)/"lossy.onnx", external=external)
                self.assertFalse(list(Path(tmp).iterdir()))

    def test_lifted_weights_and_repeated_save(self):
        class Frozen(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("gain", torch.full((4, 8), 2.), persistent=False)
                self.bias = torch.full((4, 8), 3.)

            def forward(self, x):
                return x*self.gain + self.bias

        x = torch.arange(32).float().reshape(4, 8)
        program = torch.export.export(Frozen(), (x,))
        self.assertFalse(program.state_dict)
        writer = Writer(program)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"lifted.onnx"
            for external in (False, True, False):
                writer.save(path, external=external)
                graph = onnx.load(path)
                self.assertEqual([t.name for t in graph.graph.initializer], ["gain", "bias"])
                out, = ReferenceEvaluator(graph).run(None, {"x": x.numpy()})
                torch.testing.assert_close(torch.from_numpy(out), x*2 + 3, atol=0, rtol=0)

    def test_unsupported(self):
        with self.assertRaisesRegex(ValueError, "unsupported operation"):
            self.save(torch.nn.Softmax(dim=0), torch.ones(4, 4))
