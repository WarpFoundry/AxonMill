"""Independent opset-23 fixtures. No framework or model weights required."""
import hashlib
from pathlib import Path
import tempfile
import unittest

import onnx
from onnx import TensorProto as T, helper as h

from .frontends import onnx_graph
from .onnx_source import _rotary_chunks


class StandardDecoderTest(unittest.TestCase):
    def test_weight_view_and_gemm(self):
        def load(kind, *, view=False, bias=False, **attrs):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/"tied.onnx"
                nodes = [h.make_node("Transpose", ["w"], ["wt"], perm=[1, 0])] if view else []
                nodes.append(h.make_node("Gather", ["w", "ids"], ["x"]))
                args = ["x", "wt" if view else "w"]
                if bias:
                    args.append("x")
                nodes.append(h.make_node(kind, args, ["y"], **attrs))
                graph = h.make_graph(nodes, "head", [h.make_tensor_value_info("ids", T.INT64, [3])],
                                     [h.make_tensor_value_info("y", T.BFLOAT16, [3, 7])],
                                     [h.make_tensor("w", T.BFLOAT16, [7, 4], list(range(28)))])
                onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 23)]), path)
                return onnx_graph(path)

        expected = load("Gemm", transB=1)
        self.assertEqual([n["op"] for n in expected.nodes], ["embedding", "linear"])
        for actual in (load("MatMul", view=True), load("Gemm", view=True), load("Gemm", transB=1, beta=0.)):
            self.assertEqual(actual.logical_graph(), expected.logical_graph())
            self.assertEqual(actual.identity(), expected.identity())
        for attrs in (dict(bias=True, beta=0.), dict(alpha=2.), dict(transA=1)):
            with self.assertRaisesRegex(ValueError, "bias-free Gemm"):
                load("Gemm", transB=1, **attrs)

    def graph(self, *, causal=1, scale=0.5, heads=2, kv_heads=1, axis=0, epsilon=1e-5,
              interleaved=0, wrong_dividend=False, arithmetic=()):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"decoder.onnx"
            def tensor(name, dims):
                count = 1
                for dim in dims:
                    count *= dim
                return h.make_tensor(name, T.BFLOAT16, dims, [1.]*count)

            nodes = []
            def add(kind, args, output, **attrs):
                nodes.append(h.make_node(kind, args, [output], **attrs))

            add("Gather", ["table", "ids"], "x")
            add("RMSNormalization", ["x", "weights"], "y", epsilon=epsilon)
            add("Constant", [], "axis", value=h.make_tensor("axis", T.INT64, [1], [axis]))
            add("Unsqueeze", ["y", "axis"], "q")
            attrs = dict(interleaved=interleaved) if interleaved else {}
            add("RotaryEmbedding", ["q", "cos", "sin"], "rotated", num_heads=2, **attrs)
            if scale is not None:
                add("Constant", [], "factor", value=h.make_tensor("factor", T.BFLOAT16, [], [scale]))
                add("Mul", ["rotated", "factor"], "query")
            add("Gemm", ["y", "kv"], "key", transB=1)
            add("Unsqueeze", ["key", "axis"], "keys")
            q = "rotated" if scale is None else "query"
            add("Attention", [q, "keys", "keys"], "out", is_causal=causal,
                softmax_precision=T.FLOAT, q_num_heads=heads, kv_num_heads=kv_heads,
                **({} if scale is None else {"scale": 1.}))
            for value in arithmetic:
                nodes[-1].metadata_props.add(key="muxrt.attention.arithmetic", value=value)
            add("Squeeze", ["out", "axis"], "matrix")
            add("Cast", ["matrix"], "a", to=T.FLOAT)
            add("Neg", ["a"], "b")
            add("Exp", ["b"], "c")
            add("Constant", [], "unit", value=h.make_tensor("unit", T.FLOAT, [], [1.]))
            add("Add", ["c", "unit"], "d")
            add("Div", ["b" if wrong_dividend else "a", "d"], "e")
            add("Cast", ["e"], "z", to=T.BFLOAT16)
            graph = h.make_graph(nodes, "decoder", [h.make_tensor_value_info("ids", T.INT64, [2])],
                                 [h.make_tensor_value_info("z", T.BFLOAT16, [2, 8])],
                                 [tensor("table", [8, 8]), tensor("weights", [8]), tensor("kv", [4, 8]),
                                  tensor("cos", [1, 2, 2]), tensor("sin", [1, 2, 2])])
            onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 23)]), path)
            return onnx_graph(path)

    def grouped(self, width=4, scale=4, restore=(3, 8), axis=-1, bypass=False):
        def layout(name, dims):
            return h.make_node("Constant", [], [name], value=h.make_tensor(name, T.INT64, [2], dims))

        nodes = [layout("groups", [-1, width]), h.make_node("Reshape", ["x", "groups"], ["g"]),
                 h.make_node("RMSNormalization", ["g", "w"], ["n"], axis=axis),
                 layout("tokens", restore), h.make_node("Reshape", ["n", "tokens"], ["y"])]
        if bypass:
            nodes[-1] = h.make_node("Relu", ["n"], ["y"])
        graph = h.make_graph(nodes, "grouped", [h.make_tensor_value_info("x", T.BFLOAT16, [3, 8])],
                             [h.make_tensor_value_info("y", T.BFLOAT16, list(restore))],
                             [h.make_tensor("w", T.BFLOAT16, [scale], [1.]*scale)])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"grouped.onnx"
            onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 23)]), path)
            return onnx_graph(path)

    def test_rotary_rows_preserve_bits_across_blocks(self):
        rows = [bytes.fromhex("0080817f"), bytes.fromhex("0100ffff"), bytes.fromhex("803f0000")]
        tensor = T(name="angles", data_type=T.BFLOAT16, dims=[1, 3, 2])

        def read(item, *, chunk_bytes):
            self.assertIs(item, tensor)
            self.assertEqual(chunk_bytes, 8)
            yield b"".join(rows[:2])
            yield rows[2]

        blocks = list(_rotary_chunks(read, tensor, limit=19))
        self.assertEqual(list(map(len, blocks)), [16, 8])
        self.assertEqual(b"".join(blocks), b"".join(row*2 for row in rows))

    def test_external_initializer(self):
        data = bytes.fromhex("803f")*4
        def info(name):
            return h.make_tensor_value_info(name, T.BFLOAT16, [2, 2])
        w = h.make_tensor("w", T.BFLOAT16, [2, 2], data, raw=True)
        g = h.make_graph([h.make_node("Mul", ["x", "w"], ["y"])],
                         "multiply", [info("x")], [info("y")], [w])
        model = h.make_model(g, opset_imports=[h.make_opsetid("", 17)])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"model.onnx"
            onnx.save(model, path)
            expected = onnx_graph(path).identity()
            sidecar = path.with_name(hashlib.sha256(data).hexdigest()+".data")
            onnx.save(model, path, save_as_external_data=True,
                      location=sidecar.name, size_threshold=0)
            self.assertEqual(onnx_graph(path).identity(), expected)
            pending = onnx_graph(path)
            replacement = path.parent/"replacement"
            replacement.write_bytes(bytes(len(data)))
            replacement.replace(sidecar)
            with self.assertRaisesRegex(ValueError, "changed after validation"):
                pending.package(path.parent/"out", path)
            self.assertFalse((path.parent/"out").exists())
            for invalid in (data[:-1], bytes(len(data))):
                sidecar.write_bytes(invalid)
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    onnx_graph(path)
            sidecar.unlink()
            with self.assertRaisesRegex(ValueError, "missing external"):
                onnx_graph(path)
            model = onnx.load(path, load_external_data=False)
            for entry in model.graph.initializer[0].external_data:
                if entry.key == "location":
                    entry.value = "../w.bin"
            path.write_bytes(model.SerializeToString())
            with self.assertRaisesRegex(ValueError, "outside graph directory"):
                onnx_graph(path)

    def test_stream_external_matrix_in_bounded_chunks(self):
        shape = [1025, 2048]
        size = 2*shape[0]*shape[1]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"large.onnx"
            file = path.with_name("raw.bin")
            with file.open("wb") as stream:
                stream.seek(size-1)
                stream.write(b"x")
            w = T(name="w", data_type=T.BFLOAT16, dims=shape, data_location=T.EXTERNAL)
            w.external_data.add(key="location", value=file.name)
            g = h.make_graph([h.make_node("Mul", ["x", "w"], ["y"])], "multiply",
                             [h.make_tensor_value_info("x", T.BFLOAT16, shape)],
                             [h.make_tensor_value_info("y", T.BFLOAT16, shape)], [w])
            model = h.make_model(g, opset_imports=[h.make_opsetid("", 17)])
            path.write_bytes(model.SerializeToString())
            source = onnx_graph(path)
            self.assertEqual([len(b) for b in source._chunks()], [4 << 20, 4096])
            chunks = source._chunks()
            next(chunks)
            with file.open("ab") as stream:
                stream.write(b"y")
            with self.assertRaisesRegex(ValueError, "changed while reading"):
                list(chunks)
            with self.assertRaisesRegex(ValueError, "wrong external BF16 extent"):
                onnx_graph(path)
            weight = model.graph.initializer[0]
            weight.external_data.add(key="length", value=str(size))
            path.write_bytes(model.SerializeToString())
            self.assertEqual(list(onnx_graph(path)._chunks())[-1][-1:], b"x")
            weight.external_data[-1].value = str(size-2)
            path.write_bytes(model.SerializeToString())
            with self.assertRaises((ValueError, onnx.checker.ValidationError)):
                onnx_graph(path)

    def test_large_external_offset(self):
        # A sparse file exercises 64-bit offsets without allocating a giant fixture.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"large.onnx"
            offset = (1 << 31) + 64
            data = bytes.fromhex("803f")*4
            with (path.parent/"large.bin").open("wb") as stream:
                stream.seek(offset)
                stream.write(data)
            w = h.make_tensor("w", T.BFLOAT16, [2, 2], data, raw=True)
            onnx.external_data_helper.set_external_data(w, "large.bin", offset, len(data))
            w.ClearField("raw_data")
            g = h.make_graph([h.make_node("Mul", ["x", "w"], ["y"])], "multiply",
                             [h.make_tensor_value_info("x", T.BFLOAT16, [2, 2])],
                             [h.make_tensor_value_info("y", T.BFLOAT16, [2, 2])], [w])
            path.write_bytes(h.make_model(g, opset_imports=[h.make_opsetid("", 17)]).SerializeToString())
            self.assertEqual(b"".join(onnx_graph(path)._chunks()), data)

    def test_contiguous_group_normalization(self):
        x, norm = self.grouped().nodes
        self.assertEqual((x["shape"], norm["shape"], norm["width"], norm["op"]),
                         ([3, 8], [3, 8], 4, "rms"))
        for change in (dict(width=3, scale=3), dict(scale=8), dict(axis=0),
                       dict(restore=(6, 4)), dict(bypass=True)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.grouped(**change)

    def test_attention_arithmetic_binds_graph_identity(self):
        standard = self.graph(scale=None)
        explicit = self.graph(scale=None, arithmetic=("bf16-steps",))
        self.assertEqual(standard.nodes[-2]["op"], "causal_sdpa")
        self.assertEqual(explicit.logical_graph(), self.graph().logical_graph())
        self.assertNotEqual(standard.logical_graph(), explicit.logical_graph())
        for invalid in (("unknown",), ("bf16-steps", "bf16-steps")):
            with self.assertRaisesRegex(ValueError, "attention arithmetic"):
                self.graph(scale=None, arithmetic=invalid)

    def test_normalize(self):
        graph = self.graph()
        self.assertEqual([n["op"] for n in graph.nodes],
                         ["embedding", "rms", "rotary", "linear", "causal_gqa", "silu"])
        self.assertEqual(graph.nodes[-2]["width"], 4)
        self.assertEqual(graph.constants[graph.nodes[2]["args"][1]]["shape"], [2, 4])

    def test_reject_changed_semantics(self):
        for patch in (dict(causal=0), dict(scale=0.25), dict(heads=3), dict(kv_heads=2),
                      dict(axis=1), dict(epsilon=-1.), dict(interleaved=1), dict(wrong_dividend=True)):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                self.graph(**patch)
