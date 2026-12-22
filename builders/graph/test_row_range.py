"""Check symbolic axes before packaging. Native inspection tests use an optional built worker."""
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

import onnx
from onnx import TensorProto as T, helper as h
import torch

from .frontends import onnx_graph, torch_graph
from .ir import _prepare


class RowRange(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def onnx(self, x, y):
        path = self.root/"graph.onnx"
        graph = h.make_graph([h.make_node("Relu", ["x"], ["y"])], "rows",
                             [h.make_tensor_value_info("x", T.BFLOAT16, x)],
                             [h.make_tensor_value_info("y", T.BFLOAT16, y)])
        onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 17)]), path)
        return path

    def test_torch_constraints_and_shared_ir(self):
        path = self.root/"graph.pt2"
        x = torch.ones(4, 4, dtype=torch.bfloat16)
        dynamic = ({0: torch.export.Dim("rows", min=2, max=9)},)
        torch.export.save(torch.export.export(torch.nn.ReLU(), (x,), dynamic_shapes=dynamic), path)
        for bounds in ([1, 8], [2, 10], [3, 3], [True, 4]):
            with self.assertRaises(ValueError):
                torch_graph(path, row_range=bounds)
        ir = torch_graph(path, row_range=[3, 8]).logical_graph()
        self.assertEqual(ir["row_range"], [3, 8])
        self.assertEqual(ir, onnx_graph(self.onnx(["r", 4], ["r", 4]), row_range=[3, 8]).logical_graph())
        self.assertEqual(_prepare(ir, None, 2), set())
        with self.assertRaisesRegex(ValueError, "forward execution"):
            _prepare(ir, {}, 1)
        torch.export.save(torch.export.export(torch.nn.ReLU(), (x,)), path)
        with self.assertRaisesRegex(ValueError, "shared symbolic"):
            torch_graph(path, row_range=[1, 4])

    def test_onnx_row_contract(self):
        path = self.onnx(["n", 4], ["n", 4])
        model = onnx.load(path)
        entry = model.metadata_props.add(key="muxrt.graph.row_range", value="[2,8]")
        onnx.save(model, path)
        self.assertEqual(onnx_graph(path, row_range=[3, 6]).logical_graph()["row_range"], [3, 6])
        for bounds in (None, [1, 8], [2, 9]):
            with self.assertRaises(ValueError):
                onnx_graph(path, row_range=bounds)
        for value in ("[true,8]", "null", "[1,8,9]", "[1,262145]", "broken"):
            entry.value = value
            onnx.save(model, path)
            with self.assertRaises(ValueError):
                onnx_graph(path, row_range=[2, 8])
        entry.value = "[1,8]"
        model.metadata_props.add(key=entry.key, value=entry.value)
        onnx.save(model, path)
        with self.assertRaisesRegex(ValueError, "one ONNX row contract"):
            onnx_graph(path, row_range=[2, 8])

    def test_explicit_feedback(self):
        ir = onnx_graph(self.onnx([3, 4], [3, 4])).logical_graph()
        self.assertEqual(_prepare(dict(ir, max_iterations=5), None, 1), {"carry"})
        for bound in (True, 1, 2.0, 2**32):
            with self.assertRaisesRegex(ValueError, "iteration"):
                _prepare(dict(ir, max_iterations=bound), None, 1)
        ir["nodes"][-1]["shape"] = [3, 2]
        with self.assertRaisesRegex(ValueError, "matching"):
            _prepare(dict(ir, max_iterations=5), None, 1)

    def test_no_implicit_axis_equivalence(self):
        for x, y in (([4, 4], [4, 4]), (["a", 4], ["b", 4]), (["a", "b"], ["a", "b"])):
            with self.assertRaisesRegex(ValueError, "shared symbolic"):
                onnx_graph(self.onnx(x, y), row_range=[1, 4])

    @unittest.skipUnless(os.getenv("MUXRT_TEST_GRAPH_WORKER"), "requires graph worker")
    def test_terminal_suffix_checks_both_branches_before_lowering(self):
        def node(op, *args):
            return dict(op=op, args=list(args), shape=[32, 32])

        nodes = [node("embedding", "w0"), node("linear", "n0", "w1"),
                 node("relu", "n1"), node("linear", "n0", "w2"),
                 node("mul", "n2", "n3"), node("linear", "n4", "w0")]
        constants = {f"w{i}": dict(offset=i*2048, shape=[32, 32]) for i in range(3)}
        (self.root/"weights.bin").write_bytes(bytes(3*2048))
        suffix = ["n1", "n2", "n3", "n4"]
        prefix = dict(axes=["rows"]*len(nodes), page_rows=16, prefill_rows=16,
                      fallback=None, last_logits="n5", last_rows=suffix)
        graph = dict(nodes=nodes, constants=constants, prefix=prefix,
                     generation="greedy", dtype="bf16", version=1)

        def inspect():
            request = dict(options=dict(graph=graph), max_sessions=1)
            return subprocess.run([os.environ["MUXRT_TEST_GRAPH_WORKER"], "--inspect-graph", self.root],
                                  input=json.dumps(request), capture_output=True, text=True, timeout=30)

        result = inspect()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["last_rows"], suffix)
        # A consumer bypassing the first branch makes its inclusion invalid.
        nodes[4]["args"][0] = "n0"
        self.assertIn("invalid terminal suffix", inspect().stderr)
        nodes[4]["args"][0] = "n2"
        prefix["last_rows"] = ["n1", "n3", "n4"]
        self.assertIn("invalid terminal suffix", inspect().stderr)

    @unittest.skipUnless(os.getenv("MUXRT_TEST_GRAPH_WORKER"), "requires graph worker")
    def test_multiple_terminal_queries_cannot_shrink_shared_history(self):
        def node(op, *args):
            return dict(op=op, args=list(args), shape=[32, 32])
        nodes = [node("embedding", "w0"), node("linear", "n0", "w1"),
                 node("linear", "n0", "w2"), node("causal_gqa", "n0", "n1", "n2"),
                 node("linear", "n3", "w1"), node("causal_sdpa", "n4", "n1", "n2"),
                 node("linear", "n5", "w0")]
        for index in (3, 5):
            nodes[index]["width"] = 16
        constants = {f"w{i}": dict(offset=i*2048, shape=[32, 32]) for i in range(3)}
        (self.root/"weights.bin").write_bytes(bytes(3*2048))
        prefix = dict(axes=["rows"]*len(nodes), page_rows=16, prefill_rows=16,
                      fallback=None, last_logits="n6", last_rows=["n3", "n4", "n5"])
        graph = dict(nodes=nodes, constants=constants, prefix=prefix,
                     generation="greedy", dtype="bf16", version=1)

        def inspect():
            request = dict(options=dict(graph=graph), max_sessions=1)
            return subprocess.run([os.environ["MUXRT_TEST_GRAPH_WORKER"], "--inspect-graph", self.root],
                                  input=json.dumps(request), capture_output=True, text=True, timeout=30)

        result = inspect()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["last_rows"], prefix["last_rows"])
        # n3 becomes a KV writer even if the planner omits it from its claims.
        nodes[5]["args"][2] = "n3"
        self.assertIn("invalid terminal suffix", inspect().stderr)
        nodes[5]["args"][2] = "n2"
        prefix["last_rows"].insert(0, "n2")
        self.assertIn("invalid terminal suffix", inspect().stderr)

    @unittest.skipUnless(os.getenv("MUXRT_TEST_GRAPH_WORKER") and os.getenv("MUXRT_TEST_GRAPH_LIBRARY"),
                         "requires graph worker and graph_operator fixture")
    def test_inspector_checks_each_shape_and_axis(self):
        worker = os.environ["MUXRT_TEST_GRAPH_WORKER"]
        shutil.copyfile(os.environ["MUXRT_TEST_GRAPH_LIBRARY"], self.root/"graph_ops.so")
        (self.root/"weights.bin").write_bytes(b"")
        graph = onnx_graph(self.onnx(["r", 4], ["r", 4]), row_range=[1, 8]).logical_graph()

        def inspect(**fields):
            data = dict(options=dict(graph=graph, **fields), max_sessions=1)
            return subprocess.run([worker, "--inspect-graph", self.root], input=json.dumps(data),
                                  capture_output=True, text=True, timeout=30)

        self.assertEqual(json.loads(inspect().stdout)["row_range"], [1, 8])
        graph["nodes"][1].update(op="native", operation="demo.gap")
        self.assertIn("at rows 5", inspect(operator_abi=1).stderr)
        graph["nodes"][1].update(operation="demo.square", library=1)
        self.assertIn("invalid operator library slot", inspect(operator_abi=1).stderr)
        self.assertIn("non-contiguous", inspect(operator_abi=2).stderr)
        graph["nodes"].append(dict(op="native", operation="demo.square", args=["n1"], shape=[8, 4]))
        self.assertIn("graph_ops_1.so", inspect(operator_abi=2).stderr)
        graph["nodes"].pop()
        graph["nodes"][1] = dict(op="transpose", args=["n0"], shape=[4, 4])
        graph["nodes"][0]["shape"] = [4, 4]
        graph["row_range"] = [1, 4]
        self.assertIn("dynamic row axis", inspect().stderr)
