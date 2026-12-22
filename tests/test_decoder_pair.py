import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from axonmill.compilers import decoder_pair
from axonmill.compilers.artifacts import sha


class DecoderPairTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        for name in ("host", "planner", "graph.pt2", "graph.onnx"):
            (root/name).write_text(name)
        self.dest = root/"output"

    def build(self, fault=None, *, single=False, solo=False):
        def stage(folder, fmt):
            package = folder/"package"
            package.mkdir(parents=True)
            for name in ("worker", "muxrt_model.json", "weights.bin"):
                (package/name).write_text(name)
            (folder/"mapping.json").write_text(json.dumps(dict(format=fmt, physical_plan_sha256="d"*64)))
            (folder/"deploy.json").write_text("{}")

        def plan(host, source, folder, **opts):
            self.assertEqual(source, self.root/"graph.pt2")
            stage(folder, "pt2")
            data = dict(generation="greedy", graph_sha256="a"*64, weights_sha256=sha(folder/"package/weights.bin"))
            (folder/"prefix-plan.json").write_text(json.dumps(data))

        def peer(command, check):
            self.assertTrue(check)
            self.assertEqual(command[3], self.root/("graph.pt2" if solo else "graph.onnx"))
            if single:
                self.assertEqual(command[5:], ["--inspect-source"])
                data = dict(schema="graph-source-v1", format=command[3].suffix[1:], graph_sha256="a"*64,
                            weights_sha256=sha(command[4].parent/"pt2/package/weights.bin"))
                if fault:
                    fault(data)
                command[4].write_text(json.dumps(data))
                return
            self.assertEqual(command[-4:], ["--batch-size", "2", "--max-sessions", "4"])
            self.assertTrue(Path(command[6]).is_file())
            stage(command[4], "onnx")
            if fault:
                fault(command[4])

        with patch.object(decoder_pair.prefix, "build_deployment", side_effect=plan) as build, \
                patch.object(decoder_pair.prefix, "verify_import") as verify, \
                patch.object(decoder_pair.subprocess, "run", side_effect=peer):
            decoder_pair.build(self.root/"host", self.root/"graph.pt2", None if solo else self.root/"graph.onnx",
                               self.dest, planner=self.root/"planner", greedy=True, single=single,
                               batch_size=2, max_sessions=4, max_session_mib=12)
            build.assert_called_once()
            if single:
                verify.assert_not_called()
                return
            verify.assert_called_once()
            self.assertEqual(verify.call_args.args[2:], (2, 12))
            self.assertEqual(verify.call_args.kwargs, {"max_sessions": 4})

    def test_measured_pair_reuses_verified_second_capture(self):
        def measure(host, sources, first, panels, budget, *, paired_output, **kwargs):
            for source, folder in zip(sources, (first, paired_output), strict=True):
                (folder/"package").mkdir(parents=True)
                for name in ("package/worker", "package/muxrt_model.json", "package/weights.bin", "deploy.json"):
                    (folder/name).write_text(name)
                (folder/"mapping.json").write_text(json.dumps(dict(format=source.suffix)))
            plan = dict(generation="greedy", graph_sha256="a"*64, weights_sha256=sha(first/"package/weights.bin"))
            (first/"prefix-plan.json").write_text(json.dumps(plan))
            if corrupt:
                (paired_output/"package/weights.bin").write_bytes(b"damaged")

        def verify(folder, plan, *args, **kwargs):
            decoder_pair.prefix.verify_weights(folder, plan)

        def build(single=False):
            decoder_pair.build(self.root/"host", self.root/"graph.onnx", self.root/"graph.pt2",
                               self.root/"single" if single else self.dest, planner=self.root/"planner",
                               measure_plans="auto", max_session_mib=16, single=single)

        with patch.object(decoder_pair, "measured", measure), \
                patch.object(decoder_pair.prefix, "verify_import", verify), \
                patch.object(decoder_pair.subprocess, "run", side_effect=AssertionError("reimported peer")):
            corrupt = True
            with self.assertRaisesRegex(ValueError, "changed weights"):
                build()
            self.assertFalse(self.dest.exists())
            corrupt = False
            build()
            build(single=True)
        receipt = json.loads((self.root/"single/sources.json").read_bytes())
        self.assertEqual(receipt["checked"]["format"], "pt2")
        self.assertEqual(len(list((self.root/"single").rglob("weights.bin"))), 1)
        self.assertEqual(json.loads((self.dest/"pt2/mapping.json").read_text())["format"], ".pt2")
        self.assertFalse((self.dest/"onnx/package/weights.bin").samefile(self.dest/"pt2/package/weights.bin"))

    def test_width_bundle_reimports_peer_and_binds_calibration(self):
        def stage(folder, fmt):
            (folder/"package").mkdir(parents=True)
            for name in ("package/worker", "package/muxrt_model.json", "package/weights.bin", "deploy.json"):
                (folder/name).write_text(name)
            (folder/"mapping.json").write_text(json.dumps(dict(format=fmt)))
            (folder/"deploy.json").write_text("{}")

        def baseline(host, base, folder, **options):
            stage(folder, "onnx")
            plan = dict(generation="greedy", graph_sha256="b"*64, weights_sha256=sha(folder/"package/weights.bin"))
            (folder/"prefix-plan.json").write_text(json.dumps(plan))

        def calibrate(host, base, folder, *args):
            for name in ("width-policy.json", "width-report.json"):
                (folder/name).write_text(json.dumps(dict(scheduler="round-robin")))
            return 2

        def peer(cmd, check):
            self.assertEqual(cmd[3], self.root/"graph.pt2")
            self.assertEqual(cmd[-4:], ["--batch-size", "2", "--max-sessions", "4"])
            stage(cmd[4], "pt2")
            if damaged:
                (cmd[4]/"package/muxrt_model.json").write_text("wrong width")

        def build():
            decoder_pair.build(self.root/"host", self.root/"graph.onnx", self.root/"graph.pt2",
                               self.dest, planner=self.root/"planner", single=True,
                               measure_widths=[2], max_sessions=4, max_session_mib=16)

        with patch.object(decoder_pair.prefix, "prepare_base"), \
                patch.object(decoder_pair.prefix, "build_deployment", baseline), \
                patch.object(decoder_pair, "calibrate", calibrate), \
                patch.object(decoder_pair.prefix, "verify_import"), \
                patch.object(decoder_pair.subprocess, "run", peer):
            damaged = True
            with self.assertRaisesRegex(ValueError, "frontend deployment mismatch"):
                build()
            self.assertFalse(self.dest.exists())
            damaged = False
            build()
        receipt = json.loads((self.dest/"sources.json").read_bytes())
        self.assertEqual(json.loads((self.dest/"deploy.json").read_bytes())["scheduler"], "round-robin")
        for name in ("width-policy.json", "width-report.json", "deploy.json"):
            self.assertEqual(receipt["files"][name], sha(self.dest/name))
        self.assertEqual(len(list(self.dest.rglob("weights.bin"))), 1)

    def test_width_choice_publishes_only_the_verified_winner(self):
        from axonmill.compilers import select_batch
        folder = self.root/"primary"
        def stage(dest, marker):
            (dest/"package").mkdir(parents=True)
            (dest/"package/weights.bin").write_bytes(b"weights")
            for name in ("deploy.json", "mapping.json", "package/muxrt_model.json"):
                (dest/name).write_text(marker)
        stage(folder, "baseline")
        plan = dict(weights_sha256=sha(folder/"package/weights.bin"))
        def import_graph(cmd, check):
            self.assertEqual(cmd[-5:], ["--max-sessions", "4", "--stage-widths", "2", "3"])
            stage(cmd[4]/"0", "selected")
            stage(cmd[4]/"1", "other")
            weight = cmd[4]/"1/package/weights.bin"
            weight.unlink()
            weight.hardlink_to(cmd[4]/"0/package/weights.bin")
        def output(cmd, **kwargs):
            if cmd[3] == "--measure-widths":
                self.assertEqual(cmd[-2:], ["--fixed-sessions", "4"])
                return json.dumps(dict(task="forward", max_sessions=4, widths=[1, 2, 3]))
            self.assertEqual(cmd[3], "--select")
            return str(cmd[6]/"deploy.json")
        with patch.object(decoder_pair.prefix, "verify_import"), \
                patch.object(decoder_pair.subprocess, "run", side_effect=import_graph), \
                patch.object(decoder_pair.subprocess, "check_output", side_effect=output), \
                patch.object(select_batch, "screen", return_value=dict(batch_size=2)):
            width = decoder_pair.calibrate(self.root/"host", self.root/"graph.pt2", folder, plan, [2, 3], 4, 20)
        self.assertEqual(width, 2)
        self.assertEqual((folder/"package/muxrt_model.json").read_text(), "selected")
        self.assertEqual((folder/"package/weights.bin").stat().st_nlink, 1)
        self.assertEqual(json.loads((folder/"width-policy.json").read_text())["batch_size"], 2)

    def test_replay_without_fusions_checks_worker_and_direct_stream(self):
        from axonmill.compilers import compete_plans, strategies
        identity = dict(graph_sha256="a"*64, weights_sha256="b"*64)
        req = strategies.Request(self.root, dict(identity, generation="greedy", fallback=None, prefill_rows=64), 1, 512)

        def choices(turns, *, events=False, collector=None, **offer):
            (self.root/"mapping.json").write_text(json.dumps(dict(identity, decode_graph=True, **offer)))
            with patch.object(compete_plans, "compete") as run:
                decoder_pair.measured("host", ["first", "second"], self.dest, {}, 512,
                                      fuse=False, direct_stream={"turns": turns},
                                      event_trials=events, collector=collector)
                return dict(strategies.proposals(req, run.call_args.kwargs["providers"]))

        self.assertEqual(set(choices(16)), {"contiguous"})
        self.assertEqual(set(choices(1, unpaired_decode_graph=True)), {"contiguous"})
        plans = choices(16, unpaired_decode_graph=True)
        self.assertEqual(plans["seed_graph"], dict(plans["contiguous"], decode_graph=True))
        self.assertEqual(choices(16, events=True, unpaired_decode_graph=True), plans)
        self.assertEqual(set(choices(16, collector="collector", unpaired_decode_graph=True)), {"contiguous"})
        with self.assertRaisesRegex(ValueError, "mapping digests"):
            choices(16, unpaired_decode_graph=True, weights_sha256="c"*64)

    def test_default_search_preserves_replay_control_with_fusion_enabled(self):
        from axonmill.compilers import compete_plans, strategies
        identity = dict(graph_sha256="a"*64, weights_sha256="b"*64)
        plan = dict(identity, generation="greedy", fallback=None, prefill_rows=64)
        req = strategies.Request(self.root, plan, 1, 512)
        (self.root/"mapping.json").write_text(json.dumps(dict(identity, decode_graph=True, unpaired_decode_graph=True)))
        with patch.object(compete_plans, "compete") as run, patch.object(
                compete_plans, "cross_node", return_value=[("fused", dict(plan, fused=True))]):
            decoder_pair.measured("host", ["first", "second"], self.dest, {}, 512,
                                  fuse=True, direct_stream={"turns": 16})
            choices = dict(strategies.proposals(req, run.call_args.kwargs["providers"]))
        self.assertEqual(choices["seed_graph"], dict(choices["contiguous"], decode_graph=True))
        self.assertNotIn("fused", choices["seed_graph"])
        self.assertTrue(choices["fused"]["fused"])

    def test_backend_measurement_keeps_native_rewrites_and_layouts(self):
        from axonmill.compilers import compete_plans, strategies

        def rewrite(req):
            yield "fused", dict(req.plan, fused=True)

        def backend(req, *, mode):
            yield mode, dict(req.plan, backend=mode)

        req = strategies.Request(self.root, dict(graph_sha256="a"*64, weights_sha256="b"*64,
                                                generation="greedy"), 1, 512)
        with patch.object(compete_plans, "compete") as run, \
                patch.object(compete_plans, "cross_node", rewrite), \
                patch.object(compete_plans, "linear_backends", backend):
            decoder_pair.measured("host", ["first", "second"], self.dest, {}, 512,
                                  linear_provider="cublas-prefill")
            plans = dict(strategies.proposals(req, run.call_args.kwargs["providers"]))
        self.assertEqual(set(plans), {"fused", "fused_contiguous", "contiguous", "cublas-prefill",
                                      "fused_cublas-prefill", "fused_contiguous_cublas-prefill",
                                      "contiguous_cublas-prefill"})
        self.assertEqual(plans["fused_contiguous_cublas-prefill"],
                         dict(req.plan, fused=True, contiguous_history=True, backend="cublas-prefill"))
        self.assertNotIn("backend", plans["fused_contiguous"])

    def test_external_search_observes_builtin_and_custom_trials_together(self):
        from axonmill.compilers import compete_plans, strategies

        def custom(request):
            yield "external", dict(request.plan, custom=True)

        def search(request, observations):
            self.assertEqual([row.name for row in observations], ["original", "contiguous", "external"])
            return None

        req = strategies.Request(self.root, dict(graph_sha256="a"*64, weights_sha256="b"*64,
                                                generation="greedy"), 1, 512)
        with patch.object(compete_plans, "compete") as run:
            decoder_pair.measured("host", ["first", "second"], self.dest, {}, 512, fuse=False,
                                  providers=[strategies.incumbent, custom], searches=[search],
                                  include_default_plans=True)
        options = run.call_args.kwargs
        self.assertEqual(options["searches"], [search])
        plans, rejected, _ = compete_plans.explore(req, options["providers"], options["searches"],
                                                  lambda plans: [1024]*len(plans))
        self.assertEqual(list(plans), ["original", "contiguous", "external"])
        self.assertFalse(rejected)

    def test_measurement_keeps_custom_providers_and_stream(self):
        from axonmill.compilers import compete_plans, strategies
        profile = dict(turns=16, cpu_placement="inherit")
        custom = object()
        with patch.object(compete_plans, "compete") as run:
            decoder_pair.measured("host", ["first", "second"], self.dest, {}, 512,
                                  providers=[strategies.incumbent, custom], direct_stream=profile)
            self.assertEqual(run.call_args.args[1], ["first", "second"])
            self.assertEqual(run.call_args.kwargs["direct_stream"], profile)
            self.assertEqual(run.call_args.kwargs["providers"], [custom])
            self.assertEqual(run.call_args.kwargs["min_speedup"], 1.0)

    def test_runtime_bundle_checks_staged_host_before_publication(self):
        (self.root/"bin").mkdir()
        for name in ("bin/muxrt", "bin/muxrt-cuda-probe", "LICENSE", "THIRD-PARTY-NOTICES.txt"):
            (self.root/name).write_text(name)
        host = self.root/"bin/muxrt"

        helper = self.root/"libexec/muxrt-graph/stage-runtime-v1"
        helper.parent.mkdir(parents=True)
        helper.touch()

        def stage(host, graph, peer, pair, **options):
            self.assertTrue(options["single"])
            pair.mkdir()
            (pair/"package").mkdir()
            (pair/"package/muxrt_model.json").write_text("{}")
            (pair/"sources.json").write_text(json.dumps(dict(host_sha256=digest)))

        def publish():
            decoder_pair.from_checkpoint(host, self.root, self.dest, planner=self.root/"planner",
                                         capacity=64, bundle_runtime=True)

        with patch.object(decoder_pair, "build", stage), patch.object(decoder_pair.subprocess, "run") as run, \
                patch.object(decoder_pair.text_assets, "settings", return_value={"eos": [1]}), \
                patch.object(decoder_pair.text_assets, "install"):
            digest = "stale"
            with self.assertRaisesRegex(ValueError, "runtime changed"):
                publish()
            self.assertFalse(self.dest.exists())
            digest = sha(host)
            run.side_effect = [None, OSError("generation failed")]
            with self.assertRaisesRegex(OSError, "generation failed"):
                publish()
            self.assertFalse(self.dest.exists())

            def invoke(cmd, **kwargs):
                if cmd[0] != helper:
                    return
                _, folder, expected = cmd
                self.assertEqual(expected, digest)
                (folder/"bin").mkdir()
                files = {}
                for name in ("bin/muxrt", "bin/muxrt-cuda-probe"):
                    (folder/name).write_bytes((self.root/name).read_bytes())
                    files[name] = sha(folder/name)
                (folder/"runtime.json").write_text(json.dumps(dict(schema="decoder-runtime-v1", files=files)))

            run.side_effect = invoke
            publish()
            self.assertEqual(run.call_args.args[0][0], helper)
            files = json.loads((self.dest/"runtime.json").read_bytes())["files"]
            self.assertEqual(files["bin/muxrt"], digest)
            self.assertEqual(files["bin/muxrt-cuda-probe"], sha(self.root/"bin/muxrt-cuda-probe"))

    def test_tuned_bundle_leaves_trials_on_build_host(self):
        summary = dict(selected="candidate", hardware="test GPU", max_session_mib=128)

        def stage(host, graph, peer, pair, **options):
            (pair/"competition").mkdir(parents=True)
            (pair/"competition/trials.json").write_text("{}")
            (pair/"competition/policy.json").write_text(json.dumps(dict(
                summary, ranking="decode-first", screened="candidate",
                scores={"holdout": {"candidate": {"decode_speedup": 1.1}}},
                artifact=dict(graph_sha256="a"*64), protected_graph_sha256="b"*64)))
            (pair/"sources.json").write_text(json.dumps(dict(host_sha256="host", physical_plan_sha256=physical)))

        with patch.object(decoder_pair, "build", stage), patch.object(decoder_pair.subprocess, "run"), \
                patch.object(decoder_pair.text_assets, "settings", return_value={}), \
                patch.object(decoder_pair, "bundle"):
            def publish(save_trials=None):
                decoder_pair.from_checkpoint(self.root/"host", self.root, self.dest, capacity=64, attention="sdpa", save_trials=save_trials,
                                             planner=self.root/"planner", bundle_runtime=True,
                                             measure_plans="auto", max_session_mib=128)
            physical = "c"*64
            with self.assertRaisesRegex(ValueError, "packaged physical plan"):
                publish()
            self.assertFalse(self.dest.exists())
            physical = "a"*64
            reports = self.root/"reports"
            with self.assertRaisesRegex(ValueError, "separate"):
                publish(self.dest/"reports")
            with self.assertRaises(FileExistsError):
                publish(self.root)
            publish(reports)
            self.assertEqual((reports/"trials.json").read_text(), "{}")
            self.assertEqual((reports/"sources.json").read_bytes(), (self.dest/"sources.json").read_bytes())
            self.assertEqual(json.loads((reports/"policy.json").read_bytes())["selected"], "candidate")
        self.assertFalse((self.dest/"competition").exists())
        receipt = json.loads((self.dest/"sources.json").read_bytes())
        self.assertEqual(receipt["capture_attention"], "sdpa")
        self.assertEqual(receipt["tuning"], dict(
            summary, graph_sha256="a"*64, protected_graph_sha256="b"*64,
            ranking="decode-first", screened="candidate", holdout={"decode_speedup": 1.1}))
        self.assertEqual(receipt["host_sha256"], "host")

    def test_text_bundle_from_supplied_graphs_never_recaptures(self):
        assets = self.root/"assets"
        assets.mkdir()
        (assets/"tokenizer.json").write_text("{}")
        def publish(vocab):
            (assets/"config.json").write_text(json.dumps(dict(vocab_size=vocab, eos_token_id=2)))
            decoder_pair.from_exports(self.root/"host", self.root/"graph.pt2", self.root/"graph.onnx",
                                      assets, self.dest, planner=self.root/"planner", bundle_runtime=True)
        def stage(host, source, peer, pair, **options):
            self.assertEqual((source, peer), (self.root/"graph.pt2", self.root/"graph.onnx"))
            self.assertTrue(options["single"])
            (pair/"package").mkdir(parents=True)
            nodes = [dict(shape=[64, 8]), dict(shape=[64, 1024])]
            data = dict(targets=dict(cuda=dict(worker_options=dict(graph=dict(nodes=nodes)))))
            (pair/"package/muxrt_model.json").write_text(json.dumps(data))
            (pair/"sources.json").write_text('{"host_sha256":"host"}')
        with patch.object(decoder_pair, "build", stage), patch.object(decoder_pair, "bundle") as bundle, \
                patch.object(decoder_pair, "child", side_effect=AssertionError("unexpected export")):
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                publish(512)
            self.assertFalse(self.dest.exists())
            bundle.assert_not_called()
            publish(1024)
            bundle.assert_called_once()
        self.assertEqual((self.dest/"tokenizer.json").read_text(), "{}")
        self.assertFalse((self.dest/"exports").exists())
        self.assertFalse((self.dest/"weight-audit.json").exists())
        self.assertTrue((self.root/"graph.pt2").exists())

    def test_checked_checkpoint_publication(self):
        def stage(host, graph, peer, pair, **options):
            pair.mkdir()

        with patch.object(decoder_pair.subprocess, "run"), patch.object(decoder_pair, "build", stage), \
                patch.object(decoder_pair, "audit") as audit:
            def checked(dest, single=False):
                decoder_pair.from_checkpoint(self.root/"host", self.root, dest, capacity=64,
                                             planner=self.root/"planner", audit_weights=True, single=single)
            before = set(self.root.iterdir())
            audit.side_effect = ValueError("weight mismatch")
            with self.assertRaisesRegex(ValueError, "weight mismatch"):
                checked(self.dest)
            self.assertEqual(set(self.root.iterdir()), before)
            audit.side_effect = None
            audit.return_value = dict(verified_parameters=3)
            checked(self.dest)
            self.assertEqual([p.name for p in audit.call_args.args[1:]], ["onnx", "pt2"])
            self.assertEqual(json.loads((self.dest/"weight-audit.json").read_bytes()), audit.return_value)
            checked(self.root/"single", True)
            self.assertEqual(len(audit.call_args.args), 2)
            self.assertTrue((self.root/"single/weight-audit.json").is_file())

    def test_checkpoint_export_lifetime_and_atomic_publish(self):
        def export(command, check):
            self.assertTrue(check)
            self.assertEqual(command[1:3], ["-I", "-B"])
            self.assertEqual(command[-2:], ["--capacity", "64"])
            folder = command[-3]
            folder.mkdir()
            for ext in ("onnx", "pt2", "data"):
                (folder/("decoder."+ext)).write_text(ext)

        def stage(host, graph, peer, pair, **options):
            self.assertEqual((graph.read_text(), peer.read_text()), ("onnx", "pt2"))
            self.assertEqual(options["batch_size"], 2)
            pair.mkdir()
            (pair/"pair.json").write_text("{}")
            if fail:
                raise ValueError("peer rejected")

        with patch.object(decoder_pair.subprocess, "run", side_effect=export), \
                patch.object(decoder_pair, "build", side_effect=stage):
            for fail, keep in ((True, True), (False, False), (False, True)):
                dest = self.root/str(keep)
                original = set(self.root.iterdir())
                def run():
                    decoder_pair.from_checkpoint(self.root/"host", self.root, dest, capacity=64,
                                                 planner=self.root/"planner", keep_exports=keep, batch_size=2)
                if fail:
                    with self.assertRaisesRegex(ValueError, "peer rejected"):
                        run()
                    self.assertEqual(set(self.root.iterdir()), original)
                    continue
                run()
                self.assertEqual(set(self.root.iterdir()), original | {dest})
                self.assertTrue((dest/"pair.json").is_file())
                self.assertEqual((dest/"exports/decoder.data").exists(), keep)
                with self.assertRaises(FileExistsError):
                    run()

    def test_one_source_rechecks_weights_without_claiming_peer_validation(self):
        with self.assertRaises(ValueError):
            self.build(lambda d: d.update(weights_sha256="b"*64), single=True, solo=True)
        self.assertFalse(self.dest.exists())
        self.build(single=True, solo=True)
        report = json.loads((self.dest/"sources.json").read_bytes())
        self.assertEqual(report["schema"], "decoder-source-only-v1")
        self.assertEqual(report["checked"]["format"], "pt2")
        self.assertEqual(set(report["sources"]), {"pt2"})

    def test_single_deployment_checks_both_sources(self):
        before = set(self.root.iterdir())
        for key in ("schema", "format", "graph_sha256", "weights_sha256"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "peer graph"):
                self.build(lambda d: d.update({key: "bad"}), single=True)
            self.assertEqual(before, set(self.root.iterdir()))
        self.build(single=True)
        report = json.loads((self.dest/"sources.json").read_bytes())
        self.assertEqual(report["schema"], "decoder-sources-v1")
        self.assertEqual(report["planned_from"], "pt2")
        self.assertEqual(report["physical_plan_sha256"], "d"*64)
        self.assertEqual(report["checked"]["format"], "onnx")
        self.assertEqual(set(report["sources"]), {"pt2", "onnx"})
        for name, digest in report["files"].items():
            self.assertEqual(sha(self.dest/name), digest)
        self.assertEqual(list(self.dest.rglob("weights.bin")), [self.dest/"package/weights.bin"])
        self.assertFalse((self.dest/"pair.json").exists())

    def test_once_and_no_overwrite(self):
        self.build()
        receipt = json.loads((self.dest/"pair.json").read_text())
        self.assertEqual(receipt["planned_from"], "pt2")
        for key in ("onnx", "pt2"):
            for name, digest in receipt["files"].items():
                self.assertEqual(sha(self.dest/key/name), digest)
        with self.assertRaises(FileExistsError):
            self.build()

    def test_failure_discards_both_imports(self):
        original = set(self.root.iterdir())
        for fault in (lambda p: (p/"deploy.json").write_text("changed"),
                      lambda p: (p/"package/worker").write_text("different"),
                      lambda p: (p/"mapping.json").write_bytes((p.parent/"pt2/mapping.json").read_bytes()),
                      lambda p: (p.parent/"pt2/prefix-plan.json").write_text("{}"),
                      lambda p: (self.root/"graph.onnx").write_text("changed")):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.build(fault)
            self.assertEqual(set(self.root.iterdir()), original)
