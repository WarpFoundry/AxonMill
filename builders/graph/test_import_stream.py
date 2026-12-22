"""Package live BF16 constants without retaining a second copy of the model."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import weakref

from .ir import Graph, SourceGraph, _stage_weights, inspect_plan, inspect_plans, stage_plans, stage_widths


class ImportStreamTest(unittest.TestCase):
    def test_matrix_recurrence_head_shapes(self):
        g = SourceGraph()
        x = g.input("x", [17, 12])
        w = g.bind("gate", [4, 12], lambda: bytes(96))
        y = g.emit("y", "linear", [x, w])
        args = [x, x, x, y, y]
        for width, operands in ((0, args), (129, args), (True, args), (4, args),
                                (6, [x, y, x, y, y]), (6, [x, x, x, y, w])):
            with self.subTest(width=width), self.assertRaisesRegex(ValueError, "matrix recurrence"):
                g.emit("bad", "gated_delta", operands, width=width)
        out = g.emit("update", "gated_delta", args, width=6)
        self.assertEqual(g.finish(out).nodes[-1], dict(op="gated_delta", args=args, shape=[17, 12], width=6))

    def test_matrix_operand_count_before_shape_inference(self):
        g = SourceGraph()
        x = g.input("x", [2, 2])
        for op, args in (("relu", [x, x]), ("mul", [x]), ("matmul", [x]), ("add", []),
                         ("rotary", [x, x]), ("causal_gqa", [x, x, x, x])):
            with self.subTest(op=op), self.assertRaisesRegex(ValueError, "matrix operands"):
                g.emit("bad", op, args)
        self.assertEqual(len(g.nodes), 1)

    def graph(self, read):
        g = SourceGraph()
        x = g.input("x", [2, 2])
        dead, later, first = [g.bind(name, [2, 2], lambda n=name: read(n))
                              for name in ("dead", "later", "first")]
        g.emit("unused", "add", [x, dead])
        a = g.emit("a", "mul", [x, first])
        b = g.emit("b", "mul", [a, later])
        y = g.emit("y", "add", [b, first])
        return g.finish(y)

    def test_export_inspection_reads_only_live_weights_and_never_packages(self):
        from . import cli
        with TemporaryDirectory() as tmp, patch.object(Graph, "package", side_effect=AssertionError), \
                patch("builders.graph.ir.subprocess.run", side_effect=AssertionError):
            for fmt, frontend in (("pt2", "torch_source.torch_graph"), ("onnx", "onnx_source.onnx_graph")):
                path = Path(tmp)/fmt
                reads = []
                def read(name):
                    reads.append(name)
                    return bytes(8)
                graph = self.graph(read)
                with patch("builders.graph."+frontend, return_value=graph), \
                        patch("sys.argv", ["tool", "model."+fmt, str(path), "--inspect-source"]):
                    cli.main(Path("unused-worker"))
                self.assertEqual(reads, ["first", "later"])
                self.assertEqual(json.loads(path.read_bytes()),
                                 dict(schema="graph-source-v1", format=fmt, **graph.identity()))
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["onnx", "pt2"])

    @patch("builders.graph.ir.shutil.copy2", side_effect=AssertionError("copied worker"))
    @patch("builders.graph.ir._stage_weights", side_effect=AssertionError("staged weights"))
    @patch("builders.graph.ir.subprocess.run")
    def test_inert_inspection_checks_weight_revision(self, run, stage, copy):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            package = base/"package"
            package.mkdir()
            graph = self.graph(lambda _: bytes(8))
            ir = graph.logical_graph()
            manifest = dict(abi=1, model="graph", targets=dict(cuda=dict(worker_options=dict(graph=ir))))
            (package/"muxrt_model.json").write_text(json.dumps(manifest))
            (base/"mapping.json").write_text(json.dumps(dict(sources=graph.sources, **graph.identity())))
            weights = package/"weights.bin"
            weights.write_bytes(b"".join(graph._chunks()))
            (package/"worker").write_bytes(b"untrusted")
            trusted = Path(__file__).resolve()
            plan = dict(version=1, graph_sha256=hashlib.sha256(json.dumps(ir, sort_keys=True).encode()).hexdigest(),
                        weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                        axes=["rows"]*len(ir["nodes"]), fallback="replay", history=[])
            run.return_value.returncode = 0
            run.return_value.stdout = json.dumps(dict(version=1, execution_plan=dict(states={}),
                workspace_bytes=512, state_spec=None, scratch_slots=[512]))
            result = inspect_plan(base, trusted, plan=plan)
            self.assertEqual(run.call_args.args[0], [trusted, "--inspect-graph", package])
            self.assertEqual(result["mapping"]["weights_sha256"], plan["weights_sha256"])
            self.assertEqual(result["manifest"]["targets"]["cuda"]["session_mib"], {"$device": 1})
            self.assertFalse((base/"deploy.json").exists())
            with self.assertRaisesRegex(ValueError, "weights_sha256"):
                inspect_plan(base, trusted, plan=dict(plan, weights_sha256="stale"))
            for field in ("prefil_rows", "page_rows", "unrecognized"):
                with self.assertRaisesRegex(ValueError, "unsupported prefix plan fields.*"+field):
                    inspect_plan(base, trusted, plan=dict(plan, **{field: 16}))
            mapping = dict(sources=graph.sources, **{k: plan[k] for k in ("graph_sha256", "weights_sha256")})
            for key in ("graph_sha256", "weights_sha256"):
                for wrong in ({**mapping, key: "stale"}, {k: v for k, v in mapping.items() if k != key}):
                    (base/"mapping.json").write_text(json.dumps(wrong))
                    with self.assertRaisesRegex(ValueError, "base mapping mismatch: "+key):
                        inspect_plan(base, trusted, plan=plan)
            (base/"mapping.json").write_text(json.dumps(dict(sources=graph.sources)))
            with self.assertRaisesRegex(ValueError, "base mapping mismatch"):
                inspect_plan(base, trusted, plan=plan)
            (base/"mapping.json").write_text(json.dumps(dict(sources=graph.sources, projection_layouts={})))
            with self.assertRaisesRegex(ValueError, "base mapping mismatch"):
                inspect_plan(base, trusted, plan=plan)
            (base/"mapping.json").write_text(json.dumps(mapping))
            run.assert_called_once()
            direct = dict(plan, generation="greedy", fallback=None, contiguous_history=True)
            for bad in (dict(plan, contiguous_history=True), dict(direct, contiguous_history=1),
                        dict(direct, generation=None)):
                with self.assertRaisesRegex(ValueError, "invalid contiguous"):
                    inspect_plan(base, trusted, plan=bad)
            saved = run.return_value.stdout
            info = json.loads(saved)
            info["execution_plan"]["states"]["sample"] = {}
            run.return_value.stdout = json.dumps(info)
            with self.assertRaisesRegex(ValueError, "confirm contiguous_history"):
                inspect_plan(base, trusted, plan=direct)
            joined = dict(direct, prefill_rows=16, coalesce_rows=12)
            for bad in (dict(joined, coalesce_rows=17), dict(joined, coalesce_rows=True),
                        dict(joined, history_windows={"n0": 2}), dict(joined, contiguous_history=False)):
                with self.assertRaisesRegex(ValueError, "coalescing"):
                    inspect_plan(base, trusted, plan=bad)
            with self.assertRaisesRegex(ValueError, "confirm prompt coalescing"):
                inspect_plan(base, trusted, plan=joined)
            run.return_value.stdout = json.dumps([json.loads(saved)]*2)
            alt = dict(plan, prefill_rows=8)
            with patch("builders.graph.ir.hashlib.file_digest", wraps=hashlib.file_digest) as digest:
                reports = inspect_plans(base, trusted, plans=[plan, alt])
                digest.assert_called_once()
            self.assertEqual(run.call_args.args[0], [trusted, "--inspect-plans", package])
            payload = json.loads(run.call_args.kwargs["input"])
            self.assertEqual(payload["options"]["graph"], ir)
            self.assertEqual(len(payload["prefix_variants_v1"]), 2)
            self.assertEqual(payload["prefix_variants_v1"][1]["prefix"]["prefill_rows"], 8)
            self.assertEqual(reports[0], result)
            self.assertEqual(reports[1]["manifest"]["targets"]["cuda"]["worker_options"]
                             ["graph"]["prefix"]["prefill_rows"], 8)
            for bad in ([], [plan, None], [plan, dict(plan, weights_sha256="stale")],
                        [plan, dict(plan, graph_sha256="stale")]):
                with self.assertRaises(ValueError):
                    inspect_plans(base, trusted, plans=bad)
            self.assertEqual(run.call_count, 4)

            def replace(*args, **kwargs):
                new = base/"replacement"
                new.write_bytes(weights.read_bytes())
                new.replace(weights)
                return run.return_value

            run.side_effect = replace
            with self.assertRaisesRegex(ValueError, "changed during inspection"):
                inspect_plans(base, trusted, plans=[plan, alt])
            self.assertEqual(run.call_count, 5)
            run.side_effect = None
            for malformed in (saved, "[]", "[{}, null]"):
                run.return_value.stdout = malformed
                with self.assertRaisesRegex(ValueError, "incomplete graph inspection"):
                    inspect_plans(base, trusted, plans=[plan, alt])

    def test_widths_share_one_read_but_inspect_every_batch_policy(self):
        reads = []
        graph = self.graph(lambda name: reads.append(name) or bytes(8))
        plan = dict(version=1, **graph.identity(), axes=["rows"]*len(graph.nodes),
                    fallback=None, history=[], generation="greedy", prefill_rows=2)
        reads.clear()
        info = dict(version=1, execution_plan=dict(states={"sample": {}}), workspace_bytes=512,
                    state_spec=None, scratch_slots=[512])
        with TemporaryDirectory() as tmp, patch("builders.graph.ir._inspect", return_value=[info]) as inspect:
            dest = Path(tmp)/"group"
            def stage(widths):
                stage_widths(graph, dest, __file__, plan=plan, widths=widths, max_sessions=4)
            for bad in ([], [1, 1], [True], [5], [0]):
                with self.assertRaises(ValueError):
                    stage(bad)
            self.assertEqual(reads, [])
            stage([4, 2])
            self.assertEqual(reads, ["first", "later"])
            self.assertEqual([call.args[2][0]["step_batch"]["forward"] for call in inspect.call_args_list], [4, 2])
            self.assertTrue((dest/"0/package/weights.bin").samefile(dest/"1/package/weights.bin"))
            for index, width in enumerate([4, 2]):
                manifest = json.loads((dest/str(index)/"package/muxrt_model.json").read_bytes())
                target = manifest["targets"]["cuda"]
                self.assertEqual((target["step_batch"]["forward"], target["max_sessions"]), (width, 4))
            dest = Path(tmp)/"failed"
            inspect.side_effect = [[info], ValueError("width rejected")]
            with self.assertRaisesRegex(ValueError, "width rejected"):
                stage([2, 4])
            self.assertFalse(dest.exists())

    def test_trial_group_shares_only_private_weights(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base/"package").mkdir()
            weights = base/"package/weights.bin"
            graph = self.graph(lambda _: bytes(8))
            ir = graph.logical_graph()
            manifest = dict(abi=1, model="graph", targets=dict(cuda=dict(worker_options=dict(graph=ir))))
            (weights.parent/"muxrt_model.json").write_text(json.dumps(manifest))
            (base/"mapping.json").write_text(json.dumps(dict(sources=graph.sources, **graph.identity())))
            data = b"".join(graph._chunks())
            weights.write_bytes(data)
            plan = dict(version=1, **graph.identity(), axes=["rows"]*len(ir["nodes"]), fallback="replay", history=[])
            info = dict(version=1, execution_plan=dict(states={}), workspace_bytes=512,
                        state_spec=None, scratch_slots=[512])
            with patch("builders.graph.ir._inspect", return_value=[info, info]) as inspect, \
                    patch("builders.graph.ir.hashlib.file_digest", side_effect=AssertionError("second pass")):
                dest = base/"group"
                stage_plans(base, dest, __file__, plans=[plan, plan])
                a, b = [dest/str(n)/"package/weights.bin" for n in range(2)]
                self.assertTrue(a.samefile(b))
                self.assertFalse(weights.samefile(a))
                self.assertEqual((a.parent/"muxrt_model.json").read_bytes(), (b.parent/"muxrt_model.json").read_bytes())
                with self.assertRaises(FileExistsError):
                    stage_plans(base, dest, __file__, plans=[plan, plan])
                raw = base/"export-trials"
                stage_plans(graph, raw, __file__, plans=[plan, plan])
                c, d = [raw/str(n)/"package/weights.bin" for n in range(2)]
                self.assertTrue(c.samefile(d))
                self.assertFalse(c.samefile(a))
                self.assertEqual(c.read_bytes(), data)
                self.assertEqual((raw/"1/mapping.json").read_bytes(), (dest/"1/mapping.json").read_bytes())
                bad = dict(plan, weights_sha256="0"*64)
                with self.assertRaisesRegex(ValueError, "weights_sha256"):
                    stage_plans(graph, base/"invalid", __file__, plans=[bad])
                self.assertFalse((base/"invalid").exists())

                def replace(*args, **kwargs):
                    (base/"replacement").write_bytes(data)
                    (base/"replacement").replace(weights)
                    return [info, info]

                inspect.side_effect = replace
                with self.assertRaisesRegex(ValueError, "changed during inspection"):
                    stage_plans(base, base/"bad", __file__, plans=[plan, plan])
                self.assertFalse((base/"bad").exists())
                weights.write_bytes(b"changed")
                self.assertEqual(a.read_bytes(), data)
                with self.assertRaisesRegex(ValueError, "weights_sha256"):
                    stage_plans(base, base/"bad", __file__, plans=[plan, plan])
                self.assertFalse((base/"bad").exists())

    def test_check_each_weight_before_starting_the_next(self):
        for tail in (3, 5):
            with self.subTest(tail=tail):
                g = SourceGraph()
                x = g.input("x", [2, 2])
                w = g.bind_chunks("first", [2, 2], lambda: iter((bytes(4), bytes(tail))))
                v = g.bind("later", [2, 2], lambda: self.fail("read past invalid extent"))
                y = g.emit("y", "mul", [g.emit("a", "add", [x, w]), v])
                with self.assertRaisesRegex(ValueError, "first: wrong BF16 extent"):
                    list(g.finish(y)._chunks())

    def test_repeated_hashes_and_staging_count_bytes_for_typed_views(self):
        data = bytes(range(8))
        g = Graph()
        g.bind_chunks("typed", [2, 2], lambda: (memoryview(data).cast("H"),))
        digest = hashlib.sha256(data).hexdigest()
        self.assertEqual(g.size, 8)
        self.assertEqual(g.identity()["weights_sha256"], digest)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"weights"
            self.assertEqual(_stage_weights(g._chunks(), path), (8, digest))
            self.assertEqual(path.read_bytes(), data)

    def test_manual_graph_binds_an_immutable_snapshot(self):
        g = Graph()
        data = bytearray(8)
        g.weight("gain", [2, 2], data)
        data[0] = 1
        self.assertEqual(g.identity()["weights_sha256"], hashlib.sha256(bytes(8)).hexdigest())
        with self.assertRaisesRegex(ValueError, "wrong BF16 extent"):
            g.weight("bad", [2, 2], bytes(7))
        self.assertEqual(g.size, 8)

    def test_projection_after_odd_weight_keeps_aliases_and_no_padding(self):
        calls = []
        g = SourceGraph()
        def weight(name, shape, size):
            return g.bind(name, shape, lambda: calls.append(name) or name.encode()*size)
        x = g.input("x", [3, 1])
        w = weight("w", [16, 16], 512)
        odd = weight("a", [3, 1], 6)
        lift = weight("b", [16, 1], 32)
        x = g.emit("sum", "add", [x, odd])
        x = g.emit("lift", "linear", [x, lift])
        x = g.emit("head", "linear", [x, w])
        graph = g.finish(g.emit("again", "linear", [x, w]))
        self.assertEqual([node["args"][1] for node in graph.nodes[1:]], ["w2", "w0", "w1", "w1"])
        self.assertEqual([v["offset"] for v in graph.constants.values()], [0, 32, 544])
        self.assertEqual(b"".join(graph._chunks()), b"b"*32+b"w"*512+b"a"*6)
        self.assertEqual(calls, ["b", "w", "a"])

    def test_weight_view_keeps_other_readers(self):
        g = SourceGraph()
        x = g.input("x", [4, 4])
        w = g.bind("w", [4, 4], lambda: bytes(32))
        view = g.emit("view", "transpose", [w])
        head = g.emit("head", "matmul", [x, view])
        first = g.emit("add", "add", [head, view])
        graph = g.finish(g.emit("mul", "mul", [first, view]))
        self.assertEqual([n["op"] for n in graph.nodes], ["input", "linear", "transpose", "add", "mul"])
        self.assertEqual([n["args"][-1] for n in graph.nodes[1:]], ["w0", "w0", "n2", "n2"])
        self.assertEqual(graph.size, 32)

    def test_projection_row_limit_preserves_matmul(self):
        g = SourceGraph()
        x = g.input("x", [65536, 4])
        w = g.bind("w", [7, 4], lambda: bytes(56))
        view = g.emit("view", "transpose", [w])
        graph = g.finish(g.emit("head", "matmul", [x, view]))
        self.assertEqual([n["op"] for n in graph.nodes], ["input", "transpose", "matmul"])

    def test_only_one_live_conversion(self):
        calls, refs = [], []

        def read(name):
            self.assertTrue(all(ref() is None for ref in refs))
            calls.append(name)
            data = memoryview({"first": b"a"*8, "later": b"b"*8}[name])
            refs.append(weakref.ref(data))
            return data

        result = self.graph(read)
        self.assertEqual(calls, [])
        self.assertEqual([v["offset"] for v in result.constants.values()], [0, 8])
        self.assertEqual(result.nodes[-1]["args"], ["n2", "w0"])
        expected = b"a"*8+b"b"*8
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"weights.bin"
            self.assertEqual(_stage_weights(result._chunks(), path), (16, hashlib.sha256(expected).hexdigest()))
            self.assertEqual(path.read_bytes(), expected)
        self.assertEqual(calls, ["first", "later"])
        self.assertTrue(all(ref() is None for ref in refs))
        self.assertEqual(result.identity()["weights_sha256"], hashlib.sha256(expected).hexdigest())
        self.assertEqual(calls, ["first", "later"]*2)
        self.assertTrue(all(ref() is None for ref in refs))

    @patch("builders.graph.ir.subprocess.run")
    def test_partial_output_is_never_published(self, run):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)/"deployment"
            result = self.graph(lambda name: bytes(8 if name == "first" else 7))
            with self.assertRaisesRegex(ValueError, "later: wrong BF16 extent"):
                result.package(dest, __file__)
            self.assertEqual(list(dest.parent.iterdir()), [])
            run.assert_not_called()

    @patch("builders.graph.ir.subprocess.run")
    def test_reject_plan_before_reading(self, run):
        result = self.graph(lambda _: self.fail("unexpected source read"))
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "graph_sha256"):
            result.package(Path(tmp)/"out", __file__, plan={"version": 1})
        run.assert_not_called()
