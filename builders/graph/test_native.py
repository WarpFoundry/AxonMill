from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .ir import _digest, _package
from .native import apply_regions, collapse


class NativeRegionTest(unittest.TestCase):
    def setUp(self):
        nodes = [dict(op=op, args=args, shape=[2, 4]) for op, args in (
            ("input", []), ("relu", ["n0"]), ("mul", ["n1", "w0"]),
            ("add", ["n2", "n0"]), ("relu", ["n3"]))]
        self.graph = dict(version=1, dtype="bf16", constants={"w0": dict(offset=0, shape=[2, 4])}, nodes=nodes)
        self.sources = {k: "source-"+k for k in ("w0", "n0", "n1", "n2", "n3", "n4")}
        self.region = dict(nodes=["n1", "n2"], inputs=["w0", "n0"], operation="external")
        self.plan = dict(version=1, graph_sha256=_digest(self.graph), weights_sha256="a"*64,
                         library_sha256="b"*64, regions=[self.region])

    def test_preserve_opaque_call_and_rewire_consumers(self):
        self.graph["nodes"][3] = dict(op="native", operation="keep", args=["n2"], shape=[2, 4])
        last = dict(nodes=["n4"], inputs=["n3"], operation="after")
        plan = dict(self.plan, graph_sha256=_digest(self.graph), regions=[self.region, last])
        graph, sources = collapse(self.graph, self.sources, plan)
        self.assertEqual([n["operation"] for n in graph["nodes"][1:]], ["external", "keep", "after"])
        self.assertEqual(graph["nodes"][2]["args"], ["n1"])
        self.assertEqual(graph["nodes"][3]["args"], ["n2"])
        self.assertEqual(sources["n2"], "source-n3")
        for ids in (["n3"], ["n3", "n4"]):
            area = dict(nodes=ids, inputs=["n2"], operation="replace")
            with self.assertRaisesRegex(ValueError, "existing native"):
                collapse(self.graph, self.sources, dict(plan, regions=[area]))

    @patch("builders.graph.native._package", side_effect=AssertionError("unexpected packaging"))
    @patch("builders.graph.native._read_base")
    def test_pin_existing_library(self, read, package):
        import hashlib
        import json
        self.graph["nodes"][3] = dict(op="native", operation="keep", args=["n2"], shape=[2, 4])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            read.return_value = root, self.graph, self.sources
            lib = root/"graph_ops.so"
            lib.write_bytes(b"first")
            identity = hashlib.sha256(lib.read_bytes()).hexdigest()
            plan = dict(self.plan, graph_sha256=_digest(self.graph))
            for recorded, proposed in [(identity, "b"*64), ("a"*64, identity)]:
                receipt = dict(native_plan=dict(library_sha256=recorded))
                (root/"mapping.json").write_text(json.dumps(receipt))
                with self.assertRaisesRegex(ValueError, "same library"):
                    apply_regions(root, root/"out", None, dict(plan, library_sha256=proposed), lib)

    def test_library_slots_append_and_reuse(self):
        self.graph["nodes"][3] = dict(op="native", operation="keep", args=["n2"], shape=[2, 4])
        plan = dict(self.plan, version=2, graph_sha256=_digest(self.graph),
                    slot=1, extra_library_sha256=["c"*64])
        for change in (dict(slot=0), dict(slot=True), dict(slot=2),
                       dict(extra_library_sha256=["b"*64]), dict(extra_library_sha256=["c"*64, "d"*64])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                collapse(self.graph, self.sources, dict(plan, **change))
        first, refs = collapse(self.graph, self.sources, plan)
        self.assertEqual(first["nodes"][1]["library"], 1)
        self.assertNotIn("library", first["nodes"][2])
        for slot in (0, 1):
            region = dict(operation="reuse", nodes=["n3"], inputs=["n2"])
            second, _ = collapse(first, refs, dict(plan, graph_sha256=_digest(first), slot=slot, regions=[region]))
            self.assertEqual(second["nodes"][-1].get("library", 0), slot)

    def test_order_and_edges(self):
        result, sources = collapse(self.graph, self.sources, self.plan)
        self.assertEqual(result["nodes"][1], dict(op="native", shape=[2, 4], args=["w0", "n0"],
                                                 operation="external"))
        self.assertEqual(result["nodes"][2]["args"], ["n1", "n0"])
        self.assertEqual(result["nodes"][3]["args"], ["n2"])
        self.assertEqual(sources["n1"], "source-n2")
        self.assertEqual(_digest(self.graph), self.plan["graph_sha256"])

    def test_incompatible_boundaries(self):
        for area in [dict(inputs=["n0"]), dict(inputs=["w0", "n0", "n0"]),
                     dict(nodes=["n0"]), dict(nodes=["n2", "n1"]), dict(nodes=["n1", "n4"])]:
            with self.subTest(area=area), self.assertRaises(ValueError):
                collapse(self.graph, self.sources, dict(self.plan, regions=[dict(self.region, **area)]))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            collapse(self.graph, self.sources, dict(self.plan, regions=[self.region]*2))
        self.graph["nodes"][3]["args"][1] = "n1"
        with self.assertRaisesRegex(ValueError, "identity"):
            collapse(self.graph, self.sources, self.plan)
        self.plan["graph_sha256"] = _digest(self.graph)
        with self.assertRaisesRegex(ValueError, "live value"):
            collapse(self.graph, self.sources, self.plan)

    @patch("builders.graph.ir.subprocess.run", side_effect=AssertionError("ran unverified code"))
    def test_staged_identity_before_inspection(self, run):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"library"
            path.write_bytes(b"changed")
            for key in ("weight", "library"):
                with self.assertRaisesRegex(ValueError, key+" identity"):
                    _package(self.graph, self.sources, [b"data"], root/"out", path, None, 1,
                             native=(path, self.plan))
                self.plan["weights_sha256"] = hashlib.sha256(b"data").hexdigest()
                self.assertEqual(list(root.iterdir()), [path])

    def test_noncontiguous_branch_and_second_call(self):
        # The independent branch between n1 and n3 stays visible to the second call.
        nodes = self.graph["nodes"]
        nodes[2]["args"] = ["n0", "w0"]
        nodes[3]["args"] = ["n1", "n0"]
        nodes[4] = dict(op="add", args=["n2", "n3"], shape=[2, 4])
        regions = [dict(nodes=["n4"], inputs=["n3", "n2"], operation="second"),
                   dict(nodes=["n1", "n3"], inputs=["n0"], operation="first")]
        plan = dict(self.plan, graph_sha256=_digest(self.graph), regions=regions)
        graph, sources = collapse(self.graph, self.sources, plan)
        self.assertEqual(graph["nodes"][1], nodes[2])
        self.assertEqual(graph["nodes"][2]["operation"], "first")
        self.assertEqual(graph["nodes"][3]["args"], ["n2", "n1"])
        self.assertEqual([sources[k] for k in ("n1", "n2", "n3")],
                         ["source-n2", "source-n3", "source-n4"])
        nodes[2]["args"][0] = "n1"
        with self.assertRaisesRegex(ValueError, "live value"):
            collapse(self.graph, self.sources, dict(plan, graph_sha256=_digest(self.graph)))
