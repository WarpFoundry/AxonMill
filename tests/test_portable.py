from copy import deepcopy
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from axonmill.compilers.build_optimizer import build
from tests.test_check_mixed_graphs import fixture


class PortableTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tool = self.root/"planner tool"
        build(self.tool)

    def invoke(self, *args):
        return subprocess.run([self.tool, *args], cwd=self.root, capture_output=True, text=True,
                              env=dict(PATH=os.environ["PATH"], PYTHONPATH=str(self.root)), timeout=10)

    def test_decoder_profile_keeps_offline_search_and_drops_denoiser(self):
        import ast
        from zipfile import ZipFile
        self.assertIn("denoiser-v1", self.invoke("--help").stdout)
        self.tool = self.root/"decoder"
        build(self.tool, decoder_only=True)
        with ZipFile(self.tool) as archive:
            for module in ("mixed_commands", "check_mixed_graphs", "denoiser_plan", "channel_view", "implicit_conv"):
                self.assertNotIn(f"axonmill/compilers/{module}.py", archive.namelist())
            # Include lazy imports inside command handlers, not only startup.
            for path in archive.namelist():
                for node in ast.walk(ast.parse(archive.read(path))):
                    if isinstance(node, ast.ImportFrom) and node.level == 1:
                        modules = [node.module] if node.module else [item.name for item in node.names]
                        for module in modules:
                            self.assertIn(f"axonmill/compilers/{module}.py", archive.namelist(), path)
        help_text = self.invoke("--help").stdout
        self.assertNotIn("denoiser-v1", help_text)
        self.assertNotIn("verify-v1", help_text)
        for command in ("decoder-v1", "verify-decoder-v1", "check-decoder-suite-v1", "screen-workers-v1"):
            result = self.invoke(command, "--help")
            self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--pipeline", self.invoke("decoder-v1", "--help").stdout)

    def test_graph_policy_binds_uncompressed_evidence(self):
        from tests.test_select_regions import decoder
        report = self.root/"report.gz"
        policy = self.root/"policy.json"
        data = json.dumps(decoder()).encode()
        report.write_bytes(gzip.compress(data))
        args = ("select-graph-v1", report, "--max-session-mib", "3")
        result = self.invoke(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["report_sha256"], hashlib.sha256(data).hexdigest())
        policy.write_text(result.stdout)
        verify = (*args, "--verify-policy", policy)
        self.assertIn("differs", self.invoke(*verify, "--min-speedup", "1").stderr)
        self.assertIn("at least 1", self.invoke(*args, "--min-speedup", "0.99").stderr)
        report.write_bytes(data)
        self.assertEqual(self.invoke(*verify).returncode, 0)
        report.write_bytes(data + b" ")
        changed = self.invoke(*verify)
        self.assertNotEqual(changed.returncode, 0)
        self.assertEqual(changed.stdout, "")
        self.assertIn("differs", changed.stderr)
        report.write_bytes(gzip.compress(data)[:-5])
        self.assertIn("invalid compressed report", self.invoke(*verify).stderr)

    def test_require_top_scores_rejects_token_only_reports(self):
        from tests.test_select_regions import decoder, scored
        report = self.root/"raw"
        args = ["select-graph-v1", report, "--max-session-mib", "3", "--require-top-scores"]
        report.write_text(json.dumps(decoder()))
        result = self.invoke(*args)
        self.assertEqual(result.returncode, 2)
        self.assertIn("expected decoder score evidence", result.stderr)
        report.write_text(json.dumps(scored()))
        result = self.invoke(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(json.loads(result.stdout)["require_top_scores"])

    def test_verify_check_panel_order(self):
        from tests.test_select_regions import scored, graph_digest
        report, panel = self.root/"raw", self.root/"panel"
        prompts = [dict(token_ids=[1]), dict(token_ids=[2])]
        data = scored()
        data.update(schema="decoder-replay-v3", check_cases=list(map(graph_digest, prompts)),
                    first_tokens={k: [2, 4] for k in data["artifacts"]})
        report.write_text(json.dumps(data))
        args = ["select-graph-v1", report, "--max-session-mib", "3", "--check-prompts", panel]
        panel.write_text(json.dumps(prompts))
        result = self.invoke(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        panel.write_text(json.dumps(prompts[::-1]))
        self.assertIn("different first-token check prompts", self.invoke(*args).stderr)

    def test_continuation_policy_requires_the_requested_lengths(self):
        from tests.test_select_regions import scored, graph_digest
        from axonmill.compilers.check_panel import identities
        report, panel = self.root/"raw", self.root/"panel"
        cases = [dict(token_ids=[1], check_steps=3), dict(token_ids=[3])]
        rows = identities(cases, graph_digest)
        data = scored()
        data.update(schema="decoder-replay-v4", check_cases=rows,
                    check_tokens={k: [[2, 4, 3], [5]] for k in data["artifacts"]})
        report.write_text(json.dumps(data))
        panel.write_text(json.dumps(cases))
        args = ["select-graph-v1", report, "--max-session-mib", "3", "--check-prompts", panel]
        result = self.invoke(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["check_cases_sha256"], graph_digest(rows))
        for count in (1, 2, 4):
            cases[0]["check_steps"] = count
            panel.write_text(json.dumps(cases))
            self.assertNotEqual(self.invoke(*args).returncode, 0)

    def test_width_screen_requires_explicit_capacity(self):
        from tests.test_select_batch import report
        source = self.root/"widths"
        args = ("select-decoder-width-v1", "widths", "--max-session-mib", "24")
        source.write_text(json.dumps(dict(report(), task="forward")))
        self.assertIn("fixed-capacity", self.invoke(*args).stderr)
        source.write_text(json.dumps(dict(report(), task="forward", max_sessions=6, scheduler="interactive", device_sha256="f"*64)))
        policy = json.loads(self.invoke(*args).stdout)
        self.assertEqual(policy["total_session_mib"], 24)
        self.assertEqual(policy["batch_size"], 4)

    def test_standalone_reproducible(self):
        second = self.root/"second"
        build(second)
        self.assertEqual(second.read_bytes(), self.tool.read_bytes())
        with self.assertRaises(FileExistsError):
            build(self.tool)
        (self.root/"axonmill.py").write_text("raise SystemExit(32)")
        for command in ("decoder-v1", "audit-decoder-v1", "denoiser-v1", "verify-v1", "compete-streams-v1"):
            run = self.invoke(command, "--help")
            self.assertEqual(run.returncode, 0, run.stderr)
        self.assertNotEqual(self.invoke("decoder-v2", "--help").returncode, 0)

    def test_checkpoint_mode_requires_explicit_capacity_and_local_input(self):
        command = ("decoder-v1", "--muxrt", "host", "--output", "dest")
        for args, message in (
                (("--checkpoint", ".", "--text-assets", "."), "requires --graph"),
                (("--graph", "a", "--peer-graph", "b", "--bundle-runtime"), "with --text-assets"),
                (("--graph", "a", "--peer-graph", "b", "--text-assets", ".", "--capacity", "64"),
                 "only for checkpoint export"),
                (("--checkpoint", ".", "--fast-decode", "--auto-tune"), "fixed single-session"),
                (("--checkpoint", ".", "--fast-decode", "--stream-turns", "1"), "fixed single-session"),
                (("--checkpoint", ".", "--fast-decode", "--no-fusion"), "fixed single-session"),
                (("--checkpoint", ".", "--fast-decode", "--max-sessions", "2"), "fixed single-session"),
                (("--checkpoint", "."), "positive --capacity"),
                (("--checkpoint", ".", "--include-default-plans"), "requires --auto-tune"),
                (("--checkpoint", ".", "--auto-tune"), "single session"),
                (("--graph", "a", "--auto-tune"), "requires --checkpoint or --peer-graph"),
                (("--checkpoint", ".", "--auto-tune", "--measure-widths", "2"), "already selects"),
                (("--checkpoint", ".", "--auto-tune", "--fit-history"), "already selects"),
                (("--checkpoint", ".", "--capacity", "0"), "positive --capacity"),
                (("--checkpoint", "missing", "--capacity", "64"), "local checkpoint"),
                (("--checkpoint", ".", "--peer-graph", "a"), "requires --graph"),
                (("--graph", "a", "--single-deployment"), "requires --checkpoint or --peer-graph"),
                (("--checkpoint", ".", "--width-workloads", "missing"), "requires --measure-widths"),
                (("--graph", "a", "--measure-widths", "2"), "requires --checkpoint or --peer-graph"),
                (("--checkpoint", ".", "--measure-widths", "2"), "--max-sessions and --max-session-mib"),
                (("--checkpoint", ".", "--measure-widths", "2", "2", "--max-sessions", "4",
                  "--max-session-mib", "64"), "distinct widths"),
                (("--checkpoint", ".", "--measure-widths", "2", "--stream-turns", "4"), "direct stream"),
                (("--graph", "a", "--measure-plans", "s", "h"), "requires --checkpoint or --peer-graph"),
                (("--checkpoint", ".", "--measure-plans", "s", "h"), "single session"),
                (("--graph", "a", "--peer-graph", "b", "--measure-plans", "s", "h",
                  "--max-session-mib", "32", "--batch-size", "2"), "single session"),
                (("--graph", "a", "--audit-weights"), "require --checkpoint"),
                (("--graph", "a", "--text"), "require --checkpoint"),
                (("--graph", "a", "--keep-exports"), "require --checkpoint"),
                (("--graph", "a", "--checkpoint", "."), "not allowed")):
            with self.subTest(args=args):
                result = self.invoke(*command, *args)
                self.assertEqual(result.returncode, 2)
                self.assertIn(message, result.stderr)
                self.assertFalse((self.root/"dest").exists())

    def test_auto_tune_defaults_and_workload_override(self):
        from unittest.mock import patch
        from axonmill.compilers import portable
        command = ["planner", "decoder-v1", "--graph", "a.onnx", "--peer-graph", "b.pt2",
                   "--muxrt", "host", "--output", "dest", "--max-session-mib", "128"]

        def options(*args):
            with patch("sys.argv", command + list(args)), patch.object(portable.decoder_pair, "build") as build:
                portable.main()
                return build.call_args.kwargs

        from axonmill.compilers.strategies import Request
        tool = self.program("my strategy", """
msg = json.load(sys.stdin)
role = msg["role"]
plan = msg["request"]["plan"]
if role == "transform":
    plan["steps"] = plan.get("steps", 0) + 1
result = {"propose": [], "search": None, "transform": plan}[role]
print(json.dumps(dict(version=1, result=result)))
""")
        config = self.root/"strategies.json"
        config.write_text(json.dumps(dict(schema="decoder-strategies-v1", propose=[tool.name],
                                          search=[tool.name], pipelines={"joint": [tool.name]*2})))
        extended = options("--auto-tune", "--strategy-file", str(config))
        self.assertTrue(extended["include_default_plans"])
        request = Request(self.root, dict(graph_sha256="a", weights_sha256="b"), 1, 128)
        propose, route = extended["providers"]
        self.assertEqual(list(propose(request)), [])
        self.assertEqual(list(route(request)), [("joint", dict(request.plan, steps=2))])
        self.assertIsNone(extended["searches"][0](request, ()))
        for bad in ({"schema": "other"}, {"schema": "decoder-strategies-v1"},
                    {"schema": "decoder-strategies-v1", "propose": "path"},
                    {"schema": "decoder-strategies-v1", "select": "program"}):
            config.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                portable.external.decoder_strategies(config)
        trials = options("--auto-tune", "--reserve-session", "--linear-provider",
                         "cublas-prefill-shared", "--linear-min-rows", "128")
        self.assertEqual([p.__name__ for p in trials["providers"]], ["session_trials"])
        self.assertEqual(trials["linear_min_rows"], 128)
        self.assertTrue(trials["require_top_scores"])
        descriptor = Path(__file__).resolve().parents[1]/"docs/session-trials.json"
        configured = options("--auto-tune", "--strategy-file", str(descriptor))
        self.assertEqual(configured, trials)
        bounded = options("--auto-tune", "--strategy-file", str(descriptor.with_name("bounded-prefill.json")))
        self.assertEqual(bounded, dict(trials, prefill_weight_mib=80))
        branches = options("--auto-tune", "--strategy-file", str(descriptor.with_name("independent-branches.json")))
        self.assertEqual(branches, dict(bounded, independent_branches=True))
        measured = options("--auto-tune", "--reserve-session", "--event-trials")
        self.assertTrue(measured["event_trials"] and measured["require_top_scores"])
        self.assertEqual([p.__name__ for p in measured["providers"]], ["session_trials"])
        joint = str(descriptor.with_name("joint-dispatch.json"))
        with self.assertRaises(SystemExit) as failure, patch("sys.stderr"):
            options("--auto-tune", "--strategy-file", joint)
        self.assertEqual(failure.exception.code, 2)
        self.assertEqual(options("--auto-tune", "--strategy-file", joint, "--event-trials"),
                         dict(measured, joint_dispatch=True))
        for invalid in ({"joint_dispatch": False}, {"independent_branches": 1}, {"prefill_weight_mib": 80}, {"shared_prefill_min_rows": 2, "prefill_weight_mib": True},
                        {"shared_prefill_min_rows": 128, "prefill_weight_mib": 0}, {"reserve_session": 1}, {"shared_prefill_min_rows": 1},
                        {"shared_prefill_min_rows": "128"}, {"selector": "skip"}, []):
            config.write_text(json.dumps(dict(schema="decoder-strategies-v1", trials=invalid)))
            with self.assertRaises(ValueError):
                portable.external.decoder_strategies(config)
        with_defaults = options("--auto-tune", "--reserve-session", "--include-default-plans")
        self.assertEqual([p.__name__ for p in with_defaults["providers"]], ["reserved_trials"])
        slot = options("--reserve-session")
        self.assertEqual([p.__name__ for p in slot["providers"]], ["reserved_decode"])
        fast = options("--fast-decode")
        self.assertEqual(fast["prefill_rows"], 512)
        self.assertEqual(fast["direct_stream"]["turns"], 16)
        self.assertTrue(fast["compact_diagnostics"])
        self.assertEqual([p.__name__ for p in fast["providers"]], ["fast_decode"])
        self.assertNotIn("measure_plans", fast)
        fixed = options()
        self.assertEqual(fixed["prefill_rows"], 128)
        self.assertNotIn("measure_plans", fixed)
        protected = options("--auto-tune", "--protect-graph", "e"*64)
        self.assertEqual(protected["protect_graph"], "e"*64)
        self.assertTrue(protected["require_top_scores"])
        self.assertTrue(options("--auto-tune", "--event-trials")["event_trials"])
        self.assertNotIn("event_trials", options("--auto-tune"))
        ranked = options("--auto-tune", "--decode-first", "--calibrate-with", "collector.so")
        self.assertIs(ranked["selector"], portable.select_regions.decode_first)
        self.assertEqual(ranked["collector"], Path("collector.so"))
        mixed = options("--auto-tune", "--include-default-plans", "--propose-with", "external")
        self.assertTrue(mixed["include_default_plans"])
        self.assertEqual(len(mixed["providers"]), 1)
        auto = options("--auto-tune")
        self.assertEqual(auto["prefill_rows"], "auto")
        self.assertEqual(auto["measure_plans"], "auto")
        self.assertTrue(auto["require_top_scores"])
        self.assertTrue(auto["compact_diagnostics"])
        self.assertEqual(auto["direct_stream"]["turns"], 16)
        screen, holdout = self.root/"screen", self.root/"holdout"
        screen.write_text('[{"token_ids":[1]}]')
        holdout.write_text('[{"token_ids":[2]}]')
        custom = options("--auto-tune", "--prefill-rows", "128", "--stream-turns", "8",
                         "--measure-plans", str(screen), str(holdout))
        self.assertEqual(custom["prefill_rows"], 128)
        self.assertTrue(custom["release_budget"])
        self.assertEqual(custom["direct_stream"]["turns"], 8)
        self.assertEqual(custom["measure_plans"], dict(screen=[dict(token_ids=[1])], holdout=[dict(token_ids=[2])]))

    def test_decoder_pair_receipts(self):
        self.tool = self.root/"decoder"
        build(self.tool, decoder_only=True)
        report = fixture()["decoder"]
        report["host_sha256"] = "a"*64
        report["planner_sha256"] = hashlib.sha256(self.tool.read_bytes()).hexdigest()
        final = dict(ok=dict(token_ids=[1, 2]))
        for key, row in report["imports"].items():
            row.update(source_sha256=("e" if key == "onnx" else "f")*64,
                       mapping_sha256=("b" if key == "onnx" else "c")*64, deploy_sha256="a"*64,
                       stream=[dict(partial=dict(position=3, token_ids=[1])), final,
                               dict(partial=dict(accepted_tokens=1)), final, final])
        def replay():
            (self.root/"data").write_text(json.dumps(report))
            return self.invoke("verify-decoder-v1", "data", "--require-pair")
        self.assertIn("missing decoder pair", replay().stderr)
        report["paired_import"] = dict(schema="decoder-pair-v1", planned_from="onnx",
            host_sha256=report["host_sha256"], planner_sha256=report["planner_sha256"],
            sources=dict(onnx="e"*64, pt2="f"*64), mappings=dict(onnx="b"*64, pt2="c"*64),
            files=dict.fromkeys(("deploy.json", "prefix-plan.json", "package/worker",
                                 "package/weights.bin", "package/muxrt_model.json"), "a"*64))
        self.assertEqual(replay().returncode, 0)
        report["imports"]["pt2"]["mapping_sha256"] = "b"*64
        self.assertIn("decoder pair sources", replay().stderr)
        report["imports"]["pt2"].update(mapping_sha256="c"*64, deploy_sha256="d"*64)
        self.assertIn("decoder pair files", replay().stderr)

    def test_verifier_is_bound_to_executable(self):
        identity = hashlib.sha256(self.tool.read_bytes()).hexdigest()
        data = fixture()
        final = dict(ok=dict(token_ids=[1, 2]))
        for row in data["decoder"]["imports"].values():
            row["stream"] = [dict(partial=dict(position=3, token_ids=[1])), final,
                             dict(partial=dict(accepted_tokens=1)), final, final]
        def write(digest):
            data["optimizer_sha256"] = digest
            for key in ("diffusion", "decoder"):
                data[key]["planner_sha256"] = digest
            (self.root/"report").write_text(json.dumps(data))
        write(identity)
        decoder = deepcopy(data["decoder"])
        decoder["host_sha256"] = "a"*64
        def replay(*options):
            (self.root/"decoder").write_text(json.dumps(decoder))
            return self.invoke("verify-decoder-v1", "decoder", *options)
        decoder["imports"]["pt2"]["plan_sha256"] = "b"*64
        self.assertNotEqual(replay().returncode, 0)
        decoder["matching_artifacts"]["plan_sha256"] = False
        self.assertEqual(json.loads(replay().stdout)["token_ids"], [1, 2])
        flag = "--require-prefix-replay"
        self.assertIn("prefix replay", replay(flag).stderr)
        receipt = dict(step=1, reply=dict(ok=dict(token_ids=[2])))
        decoder["imports"]["pt2"]["prefix_replay"] = [receipt]
        self.assertIn("prefix replay", replay().stderr)
        decoder["imports"]["onnx"]["prefix_replay"] = [deepcopy(receipt)]
        self.assertEqual(replay(flag).returncode, 0)
        receipt["reply"]["ok"]["token_ids"] = [3]
        self.assertIn("prefix replay", replay(flag).stderr)
        receipt["reply"]["ok"]["token_ids"] = [2]
        decoder["imports"]["pt2"]["weights_sha256"] = "b"*64
        self.assertIn("different weights", replay().stderr)
        decoder["matching_artifacts"]["weights_sha256"] = False
        self.assertIn("different weights", replay().stderr)
        self.assertEqual(self.invoke("verify-v1", "report").returncode, 0)
        self.assertNotEqual(self.invoke("verify-v1", "report", "--feedback").returncode, 0)
        write("b"*64)
        self.assertIn("this optimizer", self.invoke("verify-v1", "report").stderr)
        data["decoder"]["planner_sha256"] = identity
        (self.root/"report").write_text(json.dumps(data))
        self.assertIn("mixed optimizer", self.invoke("verify-v1", "report").stderr)

    def program(self, name, source):
        path = self.root/name
        path.write_text("#!/usr/bin/env python3\nimport sys, json\n" + source)
        path.chmod(0o700)
        return path

    def test_external_pipeline_without_internal_heuristics(self):
        package = self.root/"package"
        package.mkdir()
        for name in ("config.json", "scheduler_config.json", "worker", "diffusion_pytorch_model.safetensors"):
            (package/name).write_bytes(b"{}")
        descriptor = dict(tasks=["diffuse"], denoiser=dict(version=1, nodes=[]))
        (package/"plugin.json").write_text(json.dumps(descriptor))
        host = self.program("test host", """
from pathlib import Path
import shutil
out = Path(sys.argv[3])
dest = out/"package"
shutil.copytree(Path(sys.argv[2])/"package", dest)
task = dict(entry="denoise", phases=dict(denoise=dict(nodes=[dict(write="latent")])))
target = dict(native_worker="worker", execution_plan=dict(tasks=dict(diffuse=task)),
              max_sessions=2, session_mib={"$device": 4})
manifest = dict(files=sorted(p.name for p in dest.iterdir()), targets=dict(cuda=target), tasks=["diffuse"])
(dest/"muxrt_model.json").write_text(json.dumps(manifest))
deploy = dict(models=[dict(path="package", device="gpu", prewarm=False)])
(out/"deploy.json").write_text(json.dumps(deploy))
""")
        policy = self.program("offline method", """
msg = json.load(sys.stdin)
assert msg["version"] == 1
rows = msg["candidates"]
if msg["role"] == "select":
    assert "request" not in msg and len(rows) == 2
    result = rows[-1]["name"]
else:
    req = msg["request"]
    assert req["max_session_mib"] == 8 and req["plan"]["choices"] == []
    if msg["role"] == "propose":
        result = [dict(name="initial", plan=req["plan"])]
    else:
        assert rows[0]["session_mib"] == 8
        result = dict(name="alternate", plan=req["plan"]) if len(rows) == 1 else None
print(json.dumps(dict(version=1, result=result)))
""")
        args = ("denoiser-v1", "--base", ".", "--checkpoint", ".", "--graph", "package/plugin.json",
                "--muxrt", host, "--propose-with", policy, "--search-with", policy,
                "--max-session-mib", "8", "--output", "out")
        invalid = self.program("invalid", 'print(json.dumps(dict(version=1, result="unknown")))')
        self.assertIn("ineligible", self.invoke(*args, "--select-with", invalid).stderr)
        self.assertFalse((self.root/"out").exists())
        result = self.invoke(*args, "--select-with", policy)
        self.assertEqual(result.returncode, 0, result.stderr)
        receipt = json.loads((self.root/"out/plan-choice.json").read_bytes())
        self.assertEqual(receipt["selected"], "alternate")
        self.assertEqual(receipt["total_session_mib"], {"initial": 8, "alternate": 8})

        first = self.program("first pass", """
msg = json.load(sys.stdin)
assert msg["role"] == "transform" and not msg["candidates"]
plan = msg["request"]["plan"]
plan["scratch"] = 42
print(json.dumps(dict(version=1, result=plan)))
""")
        last = self.program("last pass", """
plan = json.load(sys.stdin)["request"]["plan"]
assert plan.pop("scratch") == 42
print(json.dumps(dict(version=1, result=plan)))
""")
        run = self.invoke(*args[:args.index("--propose-with")], "--pipeline-with", "joined",
                          first, last, "--max-session-mib", "8", "--output", "joined")
        self.assertEqual(run.returncode, 0, run.stderr)
        receipt = json.loads((self.root/"joined/plan-choice.json").read_bytes())
        self.assertEqual(receipt["total_session_mib"], {"joined": 8})
        self.assertEqual(set(receipt["trial_sha256"]), {"joined"})
        compare = (*args[:args.index("--propose-with")], "--pipeline", first, last,
                   "--max-session-mib", "8", "--output", "compare")
        self.assertIn("independent seed", self.invoke(*compare, "--feedback").stderr)
        result = self.invoke(*compare)
        self.assertEqual(result.returncode, 0, result.stderr)
        receipt = json.loads((self.root/"compare/plan-choice.json").read_bytes())
        self.assertEqual(receipt["selected"], "original")
        self.assertEqual(receipt["trial_sha256"]["original"], receipt["trial_sha256"]["pipeline"])

    def test_external_rejections(self):
        from axonmill.compilers import external, strategies
        req = strategies.Request(self.root, dict(graph_sha256="a", weights_sha256="b"), 1, None)
        for value in [dict(version=True, result=[]), dict(version=2, result=[]),
                      dict(version=1, result=[dict(name="x", plan={}, session_mib=0)]),
                      dict(version=1, result=[dict(name="x", plan=dict(req.plan, weights_sha256="c"))])]:
            bad = self.program("bad", f"print(json.dumps({value!r}))")
            with self.assertRaises(ValueError):
                list(strategies.proposals(req, [external.proposer(bad)]))

    def test_external_report_requires_matching_program(self):
        policy = self.root/"strategy"
        policy.write_bytes(b"expected")
        report = self.root/"report"
        report.write_text(json.dumps(dict(strategy_sha256=hashlib.sha256(policy.read_bytes()).hexdigest())))
        self.assertIn("requires --strategy", self.invoke("verify-v1", report).stderr)
        policy.write_bytes(b"other")
        result = self.invoke("verify-v1", report, "--strategy", policy)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("did not use this external strategy", result.stderr)
