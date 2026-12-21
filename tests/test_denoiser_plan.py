import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import shutil
from unittest.mock import patch

from axonmill.compilers.denoiser_plan import build_deployment, compile_plan


class DenoiserPlanTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        package = self.root/"package"
        package.mkdir()
        self.graph = dict(version=1, nodes=[dict(op="concat", inputs=[0, 1]), dict(op="norm", inputs=[2])])
        self.plugin = package/"plugin.json"
        self.plugin.write_text(json.dumps(dict(denoiser=self.graph, tasks=["diffuse"])))
        (package/"diffusion_pytorch_model.safetensors").write_bytes(b"data")
        (package/"worker").write_bytes(b"never execute this")

    def test_checked_publication(self):
        folder = self.plugin.parent
        for name in ("config.json", "scheduler_config.json"):
            (folder/name).write_bytes(b"{}")
        output = self.root/"out"

        def run(command, **kwargs):
            _, action, checkpoint, final, _, graph, _, proposal = command
            self.assertEqual((action, checkpoint, graph), ("import", self.root, self.plugin))
            dest = final/"package"
            shutil.copytree(folder, dest)
            profile = json.loads(self.plugin.read_bytes())
            if fault != "choice":
                profile["denoiser"]["nodes"][0]["implementation"] = "channel_view"
            (dest/"plugin.json").write_text(json.dumps(profile))
            nodes = [dict(write="latent")] if fault != "phase" else []
            task = dict(entry="denoise", phases=dict(denoise=dict(nodes=nodes)))
            target = dict(native_worker="worker", execution_plan=dict(tasks=dict(diffuse=task)))
            manifest = dict(files=sorted(p.name for p in dest.iterdir()), targets=dict(cuda=target), tasks=["diffuse"])
            (dest/"muxrt_model.json").write_text(json.dumps(manifest))
            deploy = dict(models=[dict(path="package", device="gpu", prewarm=False)])
            (final/"deploy.json").write_text(json.dumps(deploy))
            if fault == "plan":
                proposal.write_text("{}")
            elif fault in manifest["files"]:
                (dest/fault).write_bytes(b"changed")

        def build():
            build_deployment(self.plugin, self.root, self.root, self.plugin, output, views=True)

        with patch("axonmill.compilers.denoiser_plan.subprocess.run", side_effect=run):
            for fault in ("choice", "worker", "scheduler_config.json", "diffusion_pytorch_model.safetensors", "plan", "phase"):
                with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, "importer changed|missing denoising phase"):
                    build()
                self.assertFalse(output.exists())
            fault = None
            build()
            self.assertEqual(json.loads((output/"denoiser-plan.json").read_bytes()), compile_plan(self.root, views=True))
            with self.assertRaises(FileExistsError):
                build()

    def test_external_plans_and_session_budget(self):
        for name in ("config.json", "scheduler_config.json"):
            (self.plugin.parent/name).write_bytes(b"{}")
        output = self.root/"chosen"
        seed = compile_plan(self.root, views=True)

        def provider(request):
            self.assertEqual(request.plan["choices"], [])
            self.assertEqual(request.batch_size, 1)
            yield "large", dict(seed, choices=[dict(node=2, implementation="alternate")])

        def search(request, rows):
            self.assertFalse(any(p.exists() for p in paths))
            if len(rows) == 1:
                self.assertEqual(rows[0].session_mib, 20)
                return "small", seed
            self.assertEqual(rows[-1].session_mib, 12)

        def stage(host, checkpoint, graph, path, plan, *args):
            self.assertFalse(any(p.exists() for p in paths))
            paths.append(path)
            path.mkdir()
            size = 6 if plan == seed else 10
            target = dict(max_sessions=2, session_mib={"$device": size})
            return dict(targets=dict(cuda=target), changed=drift and len(paths) == 3)

        def build(budget, selector=None):
            paths.clear()
            build_deployment(self.plugin, self.root, self.root, self.plugin, output,
                             providers=[provider], searches=[search], max_session_mib=budget, selector=selector)

        paths = []
        with patch("axonmill.compilers.denoiser_plan._import", side_effect=stage):
            drift = True
            with self.assertRaisesRegex(ValueError, "manifest changed"):
                build(12)
            self.assertFalse(output.exists())
            drift = False
            with self.assertRaisesRegex(ValueError, "exceeds budget"):
                build(11)
            with self.assertRaisesRegex(ValueError, "ineligible"):
                build(12, lambda _: "large")
            self.assertFalse(output.exists())
            build(12)
            receipt = json.loads((output/"plan-choice.json").read_bytes())
            self.assertEqual(receipt["selected"], "small")
            self.assertEqual(receipt["total_session_mib"], {"large": 20, "small": 12})

    def test_invalid_session_metadata(self):
        from axonmill.compilers.denoiser_plan import _reservation
        for sessions, mib in ((True, 1), (2, True), (1, 6), (3, 5), (2, -1)):
            target = dict(max_sessions=sessions, session_mib={"$device": mib})
            with self.assertRaises(ValueError):
                _reservation(dict(targets=dict(cuda=target)), {})

    def test_bound_choices_only(self):
        plan = compile_plan(self.root, views=True)
        self.assertEqual(plan["choices"], [dict(node=2, implementation="channel_view")])
        canonical = json.dumps(self.graph, sort_keys=True, separators=(",", ":")).encode()
        self.assertEqual(plan["graph_sha256"], hashlib.sha256(canonical).hexdigest())
        self.assertEqual(plan["weights_sha256"], hashlib.sha256(b"data").hexdigest())
        self.assertEqual(set(plan), {"schema", "graph_sha256", "weights_sha256", "choices"})
        self.assertEqual(json.loads(self.plugin.read_text())["denoiser"], self.graph)

    def test_nearest_view_requires_compatible_readers(self):
        self.graph["nodes"].extend([
            dict(op="nearest", inputs=[3]),
            dict(op="project", inputs=[4], kernel=3, stride=1),
            dict(op="project", inputs=[4, 5], kernel=3, stride=1)])
        self.plugin.write_text(json.dumps(dict(denoiser=self.graph)))
        plan = compile_plan(self.root, views=True, nearest=True)
        self.assertEqual(plan["choices"], [dict(node=2, implementation="channel_view"),
                                           dict(node=4, implementation="nearest_view")])
        for patch in (dict(stride=2), dict(stride=True), dict(kernel=1), dict(inputs=[5, 4]),
                      dict(op="norm"), dict(inputs=[4, 4])):
            nodes = self.graph["nodes"]
            graph = dict(self.graph, nodes=[*nodes[:-1], dict(nodes[-1], **patch)])
            self.plugin.write_text(json.dumps(dict(denoiser=graph)))
            with self.subTest(patch=patch), self.assertRaisesRegex(ValueError, "no eligible nearest"):
                compile_plan(self.root, nearest=True)
        with self.assertRaisesRegex(ValueError, "matching"):
            compile_plan(self.root, scratch=True, nearest=True, observation={})

    def test_combined_plan_preserves_node_order(self):
        self.graph["nodes"].append(dict(op="project", inputs=[3], kernel=3, channels=64))
        source = json.dumps(dict(denoiser=self.graph)).encode()
        self.plugin.write_bytes(source)
        trace = dict(weights_sha256=hashlib.sha256(b"data").hexdigest(),
                     worker_sha256=hashlib.sha256(b"never execute this").hexdigest(),
                     descriptor_sha256=hashlib.sha256(source).hexdigest(),
                     nodes=[dict(id="a", op="norm.a", inputs=[]),
                            dict(id="b", op="unfold.b", inputs=["a"]),
                            dict(id="c", op="gemm.c", inputs=["b"])],
                     outputs=[dict(id="a", logical=3, bytes=192, shape=[3, 4, 4]),
                              dict(id="b", logical=4, bytes=1728, shape=[27, 4, 4]),
                              dict(id="c", logical=4, bytes=4096, shape=[64, 4, 4])])
        plan = compile_plan(self.root, views=True, observation=trace)
        self.assertEqual(plan["choices"], [dict(node=2, implementation="channel_view"),
                                           dict(node=4, implementation="implicit_3x3")])
        self.assertEqual(self.plugin.read_bytes(), source)

    def test_scratch_preserves_measured_choices_and_original_identity(self):
        base = compile_plan(self.root, views=True)
        self.graph["nodes"][0]["implementation"] = "channel_view"
        self.plugin.write_text(json.dumps(dict(denoiser=self.graph)))
        trace = dict(weights_sha256=hashlib.sha256(b"data").hexdigest(),
                     worker_sha256=hashlib.sha256(b"never execute this").hexdigest(),
                     descriptor_sha256=hashlib.sha256(self.plugin.read_bytes()).hexdigest(),
                     nodes=[dict(id=k, op=k, inputs=list(args)) for k, args in
                            zip("abcd", ("", "aa", "b", "c"), strict=True)],
                     outputs=[dict(id=k, bytes=256) for k in "abcd"])
        result = compile_plan(self.root, observation=trace, scratch=True)
        self.assertEqual(result, dict(base, schema="denoiser-scratch-v1", scratch_slots=[0, 1, 0]))
        with self.assertRaisesRegex(ValueError, "matching"):
            compile_plan(self.root, observation=trace, scratch=True, views=True)

    def test_trace_requires_measured_weights(self):
        trace = dict(worker_sha256=hashlib.sha256(b"never execute this").hexdigest(),
                     descriptor_sha256=hashlib.sha256(self.plugin.read_bytes()).hexdigest())
        for scratch in (False, True):
            for report in (trace, dict(trace, weights_sha256=hashlib.sha256(b"other").hexdigest())):
                with self.assertRaisesRegex(ValueError, "recapture"):
                    compile_plan(self.root, observation=report, scratch=scratch)

    def test_incompatible_sources(self):
        with self.assertRaisesRegex(ValueError, "worker"):
            compile_plan(self.root, observation=dict(worker_sha256="old"))
        with self.assertRaisesRegex(ValueError, "match descriptor"):
            compile_plan(self.root, observation=dict(
                worker_sha256=hashlib.sha256(b"never execute this").hexdigest(), descriptor_sha256="old"))
        with self.assertRaisesRegex(ValueError, "threshold"):
            compile_plan(self.root, views=True, minimum_bytes=1)
        self.graph["nodes"][0]["implementation"] = "channel_view"
        self.plugin.write_text(json.dumps(dict(denoiser=self.graph)))
        with self.assertRaisesRegex(ValueError, "unoptimized"):
            compile_plan(self.root, views=True)
