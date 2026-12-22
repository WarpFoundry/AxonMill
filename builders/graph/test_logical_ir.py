"""Data-only exchange does not invoke the worker or export a runtime."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .ir import Graph, _capabilities, _read_base


class LogicalIR(unittest.TestCase):
    def test_export_roundtrip_and_rejection(self):
        graph = Graph()
        graph.embedding("tokens", graph.weight("embedding", [4, 2], bytes(16)), 8)
        with TemporaryDirectory() as tmp, patch("subprocess.run", side_effect=AssertionError):
            root = Path(tmp)/"base"
            graph.export_ir(root)
            self.assertEqual({p.name for p in root.iterdir()}, {"graph.json", "weights.bin"})
            identity = graph.identity()
            self.assertEqual(_read_base(root, identity), (root, graph.logical_graph(), graph.sources))
            with self.assertRaises(FileExistsError):
                graph.export_ir(root)
            with self.assertRaises(ValueError):
                _read_base(root, dict(identity, weights_sha256="0"*64))
            path = root/"graph.json"
            record = json.loads(path.read_bytes())
            record["graph"]["nodes"][0]["shape"][0] += 1
            path.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                _read_base(root, identity)

    def test_target_inspection_keeps_the_worker_outside_graph_data(self):
        graph = Graph()
        graph.embedding("tokens", graph.weight("embedding", [4, 2], bytes(16)), 8)
        identity = graph.identity()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/"ir"
            worker = Path(tmp)/"worker"
            worker.write_bytes(b"test")
            info = dict(version=1, execution_plan=dict(states={}), scratch_slots=[16],
                        workspace_bytes=16, decode_graph=True, reserved_session=True)
            with patch(__package__+".ir._inspect", return_value=[info]), \
                    patch(__package__+".ir._describe", side_effect=AssertionError("unexpected deployment")):
                graph.export_ir(folder, inspect_worker=worker)
            self.assertEqual({f.name for f in folder.iterdir()}, {"weights.bin", "graph.json", "target.json"})
            report = json.loads((folder/"target.json").read_bytes())
            self.assertEqual(report["schema"], "graph-target-v1")
            self.assertEqual(report["capabilities"], dict(
                identity, stage_exports=True, decode_graph=True, reserved_session=True))
            self.assertEqual(_read_base(folder, identity)[1], graph.logical_graph())

    def test_query_dag_requires_explicit_support_for_both_levels(self):
        def flags(**info):
            return _capabilities({}, info, "g", "w")
        for capabilities in (flags(), flags(terminal_query=True), flags(terminal_query_dag=True),
                             flags(terminal_query=True, terminal_query_dag=1)):
            self.assertNotIn("terminal_query_dag", capabilities)
        self.assertIs(flags(terminal_query=True, terminal_query_dag=True)["terminal_query_dag"], True)

    def test_short_weight_stream_does_not_publish(self):
        graph = Graph()
        graph.embedding("tokens", graph.bind_chunks("weight", [4, 2], lambda: [bytes(8)]), 8)
        with TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            root = Path(tmp)/"base"
            try:
                graph.export_ir(root)
            finally:
                self.assertFalse(root.exists())
