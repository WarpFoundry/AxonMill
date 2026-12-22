"""Recovery must reproduce the plan, the original tools and both graph identities."""
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from tempfile import TemporaryDirectory
import unittest

from axonmill.compilers.artifacts import sha
from axonmill.compilers.competition import save
from axonmill.compilers.restore_decoder import Selection, restore
from axonmill.compilers.select_regions import replay_policy
from .test_select_regions import scored


class RestoreTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        self.host, self.tool = root/"host", root/"planner"
        self.host.write_bytes(b"engine")
        self.tool.write_bytes(b"planner")
        report = dict(scored(), host_sha256=sha(self.host))
        data = json.dumps(report).encode()
        report["runs"][0]["warmup_ns"] += 1
        repeat = json.dumps(report).encode()
        (root/"run-0.json").write_bytes(data)
        (root/"run-1.json.gz").write_bytes(gzip.compress(repeat))
        policy = replay_policy(data, [repeat], 3, min_speedup=1., require_top_scores=True)
        save(root/"policy.json", policy)
        artifact = policy["artifact"]
        plan = dict(graph_sha256="c"*64, weights_sha256=artifact["weights_sha256"])
        save(root/"trials.json", dict(plans={policy["selected"]: plan}))
        self.files = {"package/worker": artifact["worker_sha256"],
                      "package/weights.bin": artifact["weights_sha256"],
                      "package/muxrt_model.json": artifact["manifest_sha256"],
                      "prefix-plan.json": save(root/"plan.json", plan)}
        receipt = dict(schema="decoder-sources-v1", planned_from="onnx", host_sha256=sha(self.host),
                       planner_sha256=sha(self.tool), sources=dict(onnx="a"*64, pt2="b"*64),
                       checked=dict(plan, schema="graph-source-v1", format="pt2"),
                       tuning=dict(selected=policy["selected"], graph_sha256=artifact["graph_sha256"]),
                       files={**self.files, "mapping.json": "d"*64})
        save(root/"sources.json", receipt)

    def restore(self):
        return Selection(self.root, self.host, self.tool)

    def test_capture_mode_is_preserved_and_validated(self):
        self.assertEqual(self.restore().attention, "eager")
        path = self.root/"sources.json"
        receipt = json.loads(path.read_bytes())
        save(path, dict(receipt, capture_attention="sdpa"))
        self.assertEqual(self.restore().attention, "sdpa")
        with patch("axonmill.compilers.decoder_pair.from_checkpoint") as export:
            restore(SimpleNamespace(trials=self.root, muxrt=self.host, optimizer=self.tool,
                                    checkpoint=self.root, output=self.root/"output", capacity=640))
        self.assertEqual(export.call_args.kwargs["attention"], "sdpa")
        save(path, dict(receipt, capture_attention=["sdpa"]))
        with self.assertRaisesRegex(ValueError, "capture attention"):
            self.restore()

    def test_mixed_compression_and_preview_identity(self):
        selection = self.restore()
        selection.check(self.files, {"onnx": "d"*64})
        with self.assertRaisesRegex(ValueError, "restored files"):
            selection.check(self.files, {"onnx": "e"*64})
        with self.assertRaisesRegex(ValueError, "re-exported"):
            selection.stage(self.host, None, None, {})
        self.tool.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "original"):
            self.restore()

    def test_cannot_claim_unmeasured_checks(self):
        path = self.root/"sources.json"
        receipt = json.loads(path.read_bytes())
        receipt["tuning"]["check_cases_sha256"] = "f"*64
        save(path, receipt)
        with self.assertRaisesRegex(ValueError, "preview receipt"):
            self.restore()

    def test_changed_or_ambiguous_measurement(self):
        original = self.root/"run-0.json"
        original.write_bytes(original.read_bytes()+b" ")
        with self.assertRaisesRegex(ValueError, "recorded runs"):
            self.restore()
        (self.root/"run-0.json.gz").write_bytes(gzip.compress(original.read_bytes()))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.restore()

    def test_plan_changed_before_import(self):
        path = self.root/"trials.json"
        data = json.loads(path.read_bytes())
        next(iter(data["plans"].values()))["extra"] = True
        save(path, data)
        selection = self.restore()
        with self.assertRaisesRegex(ValueError, "selected plan"):
            selection.stage(self.host, None, self.root/"pair/onnx", selection.receipt["sources"])
