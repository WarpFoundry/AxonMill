"""Independent standard Scan and Torch Export sources for the same decoder."""
from pathlib import Path
import tempfile
import unittest

import onnx
from onnx import helper as h, TensorProto as T
import torch

from .frontends import onnx_graph, torch_graph


def step(state, row):
    q, k, v, a, b = row
    prior = torch.einsum("hkv,h->hkv", state, a.float())
    error = v.float() - torch.einsum("hk,hkv->hv", k.float(), prior)
    updated = prior + torch.einsum("hk,hv,h->hkv", k.float(), error, b.float())
    return updated, torch.einsum("hk,hkv->hv", q.float(), updated).bfloat16().contiguous()


class Decoder(torch.nn.Module):
    def __init__(self, *, wrong=False):
        super().__init__()
        self.wrong = wrong
        rng = torch.Generator().manual_seed(112)
        self.register_buffer("table", torch.eye(16, dtype=torch.bfloat16))
        for name, width in (("q", 14), ("k", 14), ("v", 16), ("a", 2), ("b", 2)):
            t = torch.randint(1 if width == 2 else -3, 4, (width, 16), generator=rng)
            self.register_buffer(name, t.bfloat16()/(4 if width == 2 else 8))

    def forward(self, ids):
        from torch._higher_order_ops.scan import scan
        x = torch.nn.functional.embedding(ids, self.table)
        q, k, v, a, b = [torch.nn.functional.linear(x, w) for w in (self.q, self.k, self.v, self.a, self.b)]
        data = (q.view(-1, 2, 7), k.view(-1, 2, 7), v.view(-1, 2, 8), a, b)
        def swapped(state, row):
            q, k, v, a, b = row
            return step(state, (k, q, v, a, b))

        _, y = scan(swapped if self.wrong else step, torch.zeros(2, 7, 8, dtype=torch.float32), data)
        return y.reshape(-1, 16)


def export_onnx(model, path, *, wrong_key=False, reverse=False, zero=0., shape=None):
    def bf(name, dims):
        return h.make_tensor_value_info(name, T.BFLOAT16, dims)

    def state(name):
        return h.make_tensor_value_info(name, T.FLOAT, [2, 7, 8])

    def einsum(eq, args, out):
        return h.make_node("Einsum", args, [out], equation=eq)

    signals = "qkvab"
    inputs = [bf(s, dims) for s, dims in zip(signals, ([2, 7], [2, 7], [2, 8], [2], [2]))]
    nodes = [h.make_node("Cast", [s], [s.upper()], to=T.FLOAT) for s in signals]
    nodes += [
        einsum("hkv,h->hkv", ["old", "A"], "prior"),
        einsum("hk,hkv->hv", ["K", "prior"], "prediction"),
        h.make_node("Sub", ["V", "prediction"], ["error"]),
        einsum("hk,hv,h->hkv", ["Q" if wrong_key else "K", "error", "B"], "delta"),
        h.make_node("Add", ["prior", "delta"], ["next"]),
        einsum("hk,hkv->hv", ["Q", "next"], "readout"),
        h.make_node("Cast", ["readout"], ["result"], to=T.BFLOAT16),
    ]
    body = h.make_graph(nodes, "step", [state("old"), *inputs], [state("next"), bf("result", [2, 8])])
    ops = [h.make_node("Gather", ["w_table", "ids"], ["x"])]
    weights = [h.make_tensor("w_"+name, T.BFLOAT16, list(t.shape), t.float().flatten().tolist())
               for name, t in model.named_buffers()]
    for name in signals:
        ops.append(h.make_node("Gemm", ["x", "w_"+name], ["proj_"+name], transB=1))

    def view(x, dims, y):
        tensor = h.make_tensor(y+"_dims", T.INT64, [len(dims)], dims)
        ops.append(h.make_node("Constant", [], [tensor.name], value=tensor))
        ops.append(h.make_node("Reshape", [x, tensor.name], [y]))

    view("proj_q", shape or [-1, 2, 7], "queries")
    view("proj_k", [-1, 2, 7], "keys")
    view("proj_v", [-1, 2, 8], "values")
    start = h.make_tensor("zero", T.FLOAT, [2, 7, 8], [zero]*112)
    ops.append(h.make_node("Constant", [], ["initial"], value=start))
    ops.append(h.make_node("Scan", ["initial", "queries", "keys", "values", "proj_a", "proj_b"],
                           ["final", "rows"], body=body, num_scan_inputs=5,
                           scan_input_directions=[int(reverse)]*5))
    view("rows", [-1, 16], "logits")
    tokens = h.make_tensor_value_info("ids", T.INT64, [49])
    graph = h.make_graph(ops, "decoder", [tokens], [bf("logits", [49, 16])], weights)
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 23)]), path)


def sources(root):
    decoder = Decoder()
    program = torch.export.export(decoder, (torch.arange(49) % 16,))
    pt, other = root/"decoder.pt2", root/"decoder.onnx"
    torch.export.save(program, pt)
    from axonmill.compilers.standard_onnx import Writer
    Writer(program).save(root/"written.onnx", external=True)
    export_onnx(decoder, other)
    return decoder, torch_graph(pt), onnx_graph(other)


class ScanTest(unittest.TestCase):
    def test_equivalent_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, left, right = sources(Path(tmp))
            self.assertEqual(left.nodes[-1]["op"], "gated_delta")
            self.assertEqual(left.nodes[-1]["width"], 7)
            self.assertEqual(left.logical_graph(), right.logical_graph())
            self.assertEqual(left.identity(), right.identity())
            self.assertEqual(onnx_graph(Path(tmp)/"written.onnx").identity(), left.identity())

    def test_wrong_torch_body(self):
        from axonmill.compilers.standard_onnx import Writer

        with tempfile.TemporaryDirectory() as tmp:
            program = torch.export.export(Decoder(wrong=True), (torch.arange(49) % 16,))
            path = Path(tmp)/"swapped.pt2"
            torch.export.save(program, path)
            with self.assertRaisesRegex(ValueError, "scan body dependency"):
                torch_graph(path)
            with self.assertRaisesRegex(ValueError, "scan body dependency"):
                Writer(program).save(path.with_suffix(".onnx"))

    def test_wrong_scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"bad.onnx"
            for changes in (dict(wrong_key=True), dict(reverse=True), dict(zero=1.), dict(shape=[-1, 7, 2])):
                export_onnx(Decoder(), path, **changes)
                with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "recurrence"):
                    onnx_graph(path)
