import hashlib
import json
import unittest
from copy import deepcopy

from axonmill.compilers.prefix_memory import compile_inspection, layout


class PrefixMemoryTest(unittest.TestCase):
    def setUp(self):
        self.nodes = [dict(id="a", inputs=[]), dict(id="b", inputs=["a"]),
                      dict(id="n0", inputs=["b"], write="n0"),
                      dict(id="logits", inputs=["b", "n0"]),
                      dict(id="sample", inputs=["logits"], write="sample")]
        self.bounds = dict(a=1024, b=256, logits=4096)
        self.plan = dict(last_logits="logits", prefill_rows=16)

    def test_metadata_matches_graph_request_and_phases(self):
        def digest(value):
            return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

        graph = dict(nodes=[dict(shape=[16, 128])])
        plan = dict(self.plan, version=1, graph_sha256=digest(graph), weights_sha256="b"*64,
                    history=["n0"], axes=["rows"], generation="greedy", fallback=None)
        graph.update(generation="greedy", prefix=dict(self.plan, axes=["rows"], fallback=None, page_rows=16))
        phases = {key: dict(nodes=deepcopy(self.nodes)) for key in ("prefill", "decode")}
        common = dict(kind="recurrent", layers=1, bytes_per_token=0)
        groups = [dict(common, format="paged-rows-v1-16-n0", dtype="bf16", bytes_per_seq=4104),
                  dict(common, format="paged-rows-v1-16-sample", dtype="i32", bytes_per_seq=72)]
        execution = dict(states=dict(n0=dict(group=0, recovery="replay"), sample=dict(group=1, recovery="replay")),
                         tasks=dict(forward=dict(phases=phases)))
        target = dict(worker_options=dict(graph=graph), execution_plan=execution,
                      state_spec=dict(groups=groups), session_mib={"$device": 1}, max_sessions=1)
        mapping = dict(graph_sha256=digest(graph), weights_sha256=plan["weights_sha256"],
                       scratch_bounds=self.bounds, scratch_slots=[4096, 256])
        report = dict(version=1, mapping=mapping, manifest=dict(targets=dict(cuda=target)))
        saved = deepcopy(report)
        self.assertEqual(compile_inspection(report, plan, 1, True),
                         dict(plan, scratch_slots=[0, 1, 0], diagnostic_rows=4))
        self.assertEqual(report, saved)
        # Providers may differ across phases only after their individual
        # bindings have been checked by verify_target.
        from unittest.mock import patch
        variant = deepcopy(report)
        stages = variant["manifest"]["targets"]["cuda"]["execution_plan"]["tasks"]["forward"]["phases"]
        for phase in stages.values():
            for node in phase["nodes"]:
                node["op"] = "linear.0"
        stages["prefill"]["nodes"][0]["op"] = "cublas_linear.0"
        with patch("axonmill.compilers.prefix_memory.verify_target"):
            bound = dict(plan, linear_providers={"w0": {"prefill": "cublas", "decode": "native"}})
            self.assertEqual(compile_inspection(variant, bound, 1, True)["diagnostic_rows"], 4)
            stages["decode"]["nodes"][1]["inputs"] = []
            with self.assertRaisesRegex(ValueError, "shared prefill"):
                compile_inspection(variant, bound, 1, True)
        for bad in (64, 72.0, 136):
            groups[1]["bytes_per_seq"] = bad
            with self.assertRaisesRegex(ValueError, "page reservation"):
                compile_inspection(report, plan, 1)
        groups[1]["bytes_per_seq"] = 72
        with self.assertRaisesRegex(ValueError, "session reservation"):
            compile_inspection(report, plan, 2)
        with self.assertRaisesRegex(ValueError, "inspection v1"):
            compile_inspection(dict(report, version=True), plan, 1)
        with self.assertRaisesRegex(ValueError, "inspection does not match"):
            compile_inspection(report, dict(plan, weights_sha256="a"*64), 1)
        from axonmill.compilers.prefix import verify_target
        expanded = dict(target, max_sessions=4, step_batch=dict(forward=2), open_batch=["forward"])
        verify_target(expanded, plan, 2, 4, max_sessions=4)
        with self.assertRaisesRegex(ValueError, "4 MiB exceeds budget"):
            verify_target(expanded, plan, 2, 3, max_sessions=4)
        with self.assertRaisesRegex(ValueError, "batch policy"):
            verify_target(expanded, plan, 1, 4, max_sessions=4)
        with self.assertRaisesRegex(ValueError, "session reservation"):
            verify_target(expanded, plan, 2, 4)
        with self.assertRaisesRegex(ValueError, "session capacity"):
            verify_target(expanded, plan, 2, 4, max_sessions=1)
        phases["decode"]["nodes"].pop()
        with self.assertRaisesRegex(ValueError, "shared prefill"):
            compile_inspection(report, plan, 1)

    def test_preserve_diagnostics_by_default(self):
        total, result = layout(self.nodes, self.bounds, self.plan)
        self.assertEqual(result, dict(self.plan, scratch_slots=[0, 1, 0]))
        self.assertEqual(total, 4352)

    def test_use_existing_capacity_for_optional_trace(self):
        total, result = layout(self.nodes, self.bounds, self.plan, 256)
        self.assertEqual(total, 1280)
        self.assertEqual(result, dict(self.plan, scratch_slots=[0, 1, 0], diagnostic_rows=4))
        self.assertEqual(self.bounds["logits"], 4096)
        self.assertNotIn("scratch_slots", self.plan)

    def test_no_persistent_or_unknown_slots(self):
        for bad in (dict(n0=256), dict(missing=256), dict(a=-1), dict(b=True)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                layout(self.nodes, dict(self.bounds, **bad), self.plan)
        with self.assertRaisesRegex(ValueError, "bound mismatch"):
            layout(self.nodes, self.bounds, self.plan, 512)
