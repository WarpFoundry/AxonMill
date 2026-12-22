from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from axonmill.compilers import promotion
from tests import test_qualify_decoder


class PromotionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        fixture = test_qualify_decoder.QualificationTest()
        fixture.setUp()
        self.labels, self.perf, self.quality = fixture.labels, fixture.perf, fixture.quality
        self.perf["identity"]["session_mib"] = 4
        self.quality.update(comparison="frontends-v1", sources=dict(onnx="a"*64, pt2="b"*64),
                            mappings=dict(onnx="c"*64, pt2="d"*64),
                            answers=dict(onnx=[1], pt2=[1], vllm=[1]))

    def trial(self, name, manifest="a"*64):
        quality, perf = deepcopy(self.quality), deepcopy(self.perf)
        perf["identity"]["manifest_sha256"] = manifest
        quality["identities"] = {fmt: deepcopy(perf["identity"]) for fmt in ("onnx", "pt2")}
        return name, quality, perf

    def test_selection_replay_binds_external_plan_and_sources(self):
        from tests.test_select_regions import decoder

        trial = decoder()
        raw = json.dumps(trial).encode()
        trial["runs"][0]["warmup_ns"] += 1
        repeat = json.dumps(trial).encode()
        for i, data in enumerate((raw, repeat)):
            (self.root/f"run-{i}.json.gz").write_bytes(gzip.compress(data))
        policy = promotion.replay_policy(raw, [repeat], 8, min_speedup=1.0)
        ident = dict(policy["artifact"])
        ident["plan_sha256"] = ident.pop("graph_sha256")
        perf = {k: trial[k] for k in ("hardware", "host_sha256", "device_sha256")}
        quality = dict(panel_sha256="p", sources={"pt2": "a", "onnx": "b"}, mappings={"pt2": "c", "onnx": "d"})
        receipt = dict(schema="decoder-pair-v1", host_sha256=perf["host_sha256"], sources=quality["sources"],
                       mappings=quality["mappings"], files={"package/worker": ident["worker_sha256"],
                       "package/weights.bin": ident["weights_sha256"],
                       "package/muxrt_model.json": ident["manifest_sha256"]})
        build = dict(**perf, receipt=receipt, selection=policy, labels_sha256="labels", panel_sha256="p")
        (self.root/"build.json").write_text(json.dumps(build))
        perf.update(identity=ident)
        def verify():
            return promotion.verify_selection(self.root, quality, perf, "labels")
        self.assertEqual(verify()["selected"], policy["selected"])
        from axonmill.compilers.decoder_suite import load_workload
        labels = self.root/"labels.json.gz"
        labels.write_bytes(gzip.compress(b"{}"))
        build["labels_sha256"] = hashlib.sha256(labels.read_bytes()).hexdigest()
        (self.root/"build.json").write_text(json.dumps(build))
        for engine in ("vllm", "sglang"):
            for key, value in (("answers", quality), ("perf", perf)):
                (self.root/f"{engine}-{key}.json.gz").write_bytes(gzip.compress(json.dumps(value).encode()))
        self.assertEqual(load_workload(labels, self.root, True)[1]["selected"], policy["selected"])
        labels.write_text("{}")
        with self.assertRaisesRegex(ValueError, "different selection"):
            load_workload(labels, self.root, True)
        self.assertIsNone(load_workload(labels, self.root, False)[1])
        build["labels_sha256"] = "labels"
        (self.root/"build.json").write_text(json.dumps(build))
        quality["panel_sha256"] = "stale"
        with self.assertRaisesRegex(ValueError, "different selection"):
            verify()
        quality["panel_sha256"] = "p"
        ident["plan_sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "another deployment"):
            verify()

    def test_portable_archived_reports_preserve_decision_and_raw_identity(self):
        import subprocess
        from axonmill.compilers.build_optimizer import build

        _, quality, perf = self.trial("sample")
        for sample in perf["runs"][0]["samples"]:
            sample["remaining_ms"] = 999
        tool = self.root/"optimizer"
        build(tool)
        (self.root/"labels").write_bytes(gzip.compress(json.dumps(self.labels).encode()))
        command = [tool, "promote-decoder-v1", "--labels", "labels",
                   "--candidate", "sample", "answers", "perf"]

        def run(*args):
            return subprocess.run([*command, *args], cwd=self.root, capture_output=True, timeout=10)

        for name, report in (("answers", quality), ("perf", perf)):
            (self.root/name).write_text(json.dumps(report))
        original = run()
        self.assertEqual(original.returncode, 1, original.stderr)
        for name in ("answers", "perf"):
            path = self.root/name
            path.write_bytes(gzip.compress(path.read_bytes()))
        replay = run()
        self.assertEqual((replay.returncode, replay.stdout), (1, original.stdout))
        verbose = run("--details")
        self.assertEqual(verbose.returncode, 1)
        expanded = json.loads(verbose.stdout)
        checks = expanded["trials"]["sample"].pop("checks")
        self.assertFalse(checks["vllm"]["passed"])
        self.assertEqual(checks["vllm"]["failures"], expanded["trials"]["sample"]["failures"])
        self.assertEqual(expanded, json.loads(original.stdout))
        path.write_bytes(path.read_bytes()[:-5])
        broken = run()
        self.assertEqual(broken.returncode, 2)
        self.assertIn(b"invalid compressed report", broken.stderr)

    def test_profiled_capture_must_use_deployment_defaults(self):
        trial = self.trial("configured")
        _, quality, perf = trial
        config = dict(cpu_placement="pair", launcher=[0, 1, 2], active=[0, 2], topology=[[0, 0], [0, 2]], stream_turns=16)
        quality["placements"] = dict(onnx=config, pt2=config)
        for row in perf["runs"]:
            if row["engine"] == "muxrt":
                row["runtime"] = config
        for item in (perf["identity"], *quality["identities"].values()):
            item["direct_stream"] = dict(turns=16, cpu_placement="pair")
        self.assertEqual(promotion.select(self.labels, [trial])["selected"], "configured")
        for cores in (None, [[0, 1], [0, 1]], [[0, 1], [1, 2]], [[0, True], [0, 2]]):
            quality["placements"]["onnx"] = dict(config, topology=cores)
            with self.assertRaisesRegex(ValueError, "physical core"):
                promotion.select(self.labels, [trial])
        quality["placements"]["onnx"] = config
        config["stream_turns"] = 1
        with self.assertRaisesRegex(ValueError, "stream settings"):
            promotion.select(self.labels, [trial])

    def profile_trial(self, name, cpu="inherit", turns=16, launcher=(0, 1, 2)):
        fixture = test_qualify_decoder.QualificationTest()
        fixture.setUp()
        reports = fixture.paired()
        config = dict(cpu_placement=cpu, launcher=list(launcher), active=list(launcher), stream_turns=turns)
        if cpu == "pair":
            config.update(active=[0, 2], topology=[[0, 0], [0, 2]])
        for quality, perf in (reports[:2], reports[2:]):
            quality["device_sha256"] = perf["device_sha256"] = "e"*64
            quality["placements"] = dict(onnx=config, pt2=config)
            for run in perf["runs"][::3]:
                run["runtime"] = config
            for item in (perf["identity"], *quality["identities"].values()):
                item.update(session_mib=4, plan_sha256="c"*64,
                            direct_stream=dict(turns=turns, cpu_placement=cpu))
        return name, *reports

    def test_same_graph_with_distinct_measured_stream_policies(self):
        base = self.profile_trial("base")
        short = self.profile_trial("short", turns=1)
        pair = self.profile_trial("pair", cpu="pair")
        for trial in (base, short):
            for sample in trial[4]["runs"][3]["samples"]:
                sample["remaining_ms"] = 24
        result = promotion.select(self.labels, [base, short, pair])
        self.assertEqual(result["selected"], "pair")
        self.assertEqual(result["trials"]["short"]["direct_stream"]["turns"], 1)
        policy = promotion.deployment_policy(pair[2], result)
        self.assertEqual(policy["artifact"]["direct_stream"], dict(turns=16, cpu_placement="pair"))
        with self.assertRaisesRegex(ValueError, "different measured stream winner"):
            promotion.deployment_policy(base[2], result)
        with self.assertRaisesRegex(ValueError, "duplicate measured"):
            promotion.select(self.labels, [base, self.profile_trial("alias")])

    def test_stream_comparison_requires_same_resources_and_outputs(self):
        base = self.profile_trial("base")
        with self.assertRaisesRegex(ValueError, "different workload"):
            promotion.select(self.labels, [base, self.profile_trial("other", launcher=(0, 1, 2, 3))])
        pair = self.profile_trial("pair", cpu="pair")
        moved = self.profile_trial("moved", cpu="pair", turns=1)
        moved[2]["runs"][0]["runtime"].update(active=[0, 1], topology=[[0, 0], [0, 1]])
        with self.assertRaisesRegex(ValueError, "active CPUs changed"):
            promotion.select(self.labels, [pair, moved])
        for field in ("plan", "answer", "token"):
            other = self.profile_trial("other", cpu="pair")
            for quality, perf in (other[1:3], other[3:]):
                if field == "plan":
                    for item in (perf["identity"], *quality["identities"].values()):
                        item["plan_sha256"] = "d"*64
                elif field == "answer":
                    quality["answers"].update(onnx=[2], pt2=[2])
                else:
                    for run in perf["runs"][::3]:
                        run["samples"][0]["ids"][-1] = 2
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "stream policy changed"):
                promotion.select(self.labels, [base, other])

    def test_gate_before_selector(self):
        slow = self.trial("slow")
        for row in slow[2]["runs"][3]["samples"]:
            row["remaining_ms"] = 24
        good = self.trial("good", "b"*64)
        def choose(rows):
            row, = rows
            self.assertEqual(row.name, "good")
            self.assertEqual((row.first_speedup, row.decode_speedup), (1.1, 1.15))
            return row.name
        result = promotion.select(self.labels, [slow, good], selector=choose)
        self.assertEqual(result["selected"], "good")
        self.assertIn("decode_speedup@512", result["trials"]["slow"]["failures"])
        with self.assertRaisesRegex(ValueError, "ineligible"):
            promotion.select(self.labels, [slow, good], selector=lambda rows: "slow")
        self.assertIsNone(promotion.select(self.labels, [slow], selector=self.fail)["selected"])
        self.assertIsNone(promotion.select(self.labels, [good], budget=3, selector=self.fail)["selected"])

    def test_no_mixed_or_duplicate_panels(self):
        trial = self.trial("seed")
        with self.assertRaisesRegex(ValueError, "duplicate measured"):
            promotion.select(self.labels, [trial, self.trial("copy")])
        other = self.trial("other", "f"*64)
        other[2]["prompts_sha256"] = "1"*64
        with self.assertRaisesRegex(ValueError, "different workload"):
            promotion.select(self.labels, [trial, other])

    def text_source(self):
        source = self.root/"trial"
        folder = source/"package"
        folder.mkdir(parents=True)
        deploy = dict(models=[dict(path="package", device="gpu", prewarm=False)])
        (source/"deploy.json").write_text(json.dumps(deploy))
        target = dict(max_sessions=1, session_mib={"$device": 4}, native_worker="worker")
        manifest = dict(model="graph", tasks=["forward"], targets=dict(cuda=target), files=["worker", "weights.bin"])
        for name, key, data in (("worker", "worker", b"worker"), ("weights.bin", "weights", b"weights"),
                                ("muxrt_model.json", "manifest", json.dumps(manifest).encode())):
            (folder/name).write_bytes(data)
            self.perf["identity"][key+"_sha256"] = hashlib.sha256(data).hexdigest()
        (folder/"extra").write_bytes(b"excluded")
        tokenizer = b"tokenizer"
        self.labels["tokenizer"] = self.quality["tokenizer_sha256"] = self.perf["tokenizer_sha256"] = hashlib.sha256(tokenizer).hexdigest()
        (source/"tokenizer.json").write_bytes(tokenizer)
        (source/"text.json").write_text(json.dumps(dict(schema="decoder-text-v1", eos_token_ids=[2],
            tokenizer_sha256=self.perf["tokenizer_sha256"], manifest_sha256=self.perf["identity"]["manifest_sha256"])))
        return source

    def test_standalone_suite_publication_is_atomic(self):
        import subprocess
        from axonmill.compilers.build_optimizer import build
        from axonmill.compilers.artifacts import sha
        from tests.test_select_regions import scored

        tool = self.root/"optimizer"
        build(tool)
        source = self.text_source()
        host = self.root/"bin/muxrt"
        host.parent.mkdir()
        host.write_text('#!/bin/sh\nif test "$2" = --help; then echo generate; exit; fi\ntest "$1" = generate && test -f "$2/policy.json"\n')
        host.chmod(0o755)
        self.install_stage_helper()
        for filename in ("bin/muxrt-cuda-probe", "LICENSE", "THIRD-PARTY-NOTICES.txt"):
            (self.root/filename).write_text(filename)
        labels = self.root/"labels.gz"
        labels.write_bytes(gzip.compress(json.dumps(dict(self.labels, data="f"*64)).encode()))
        output = self.root/"release"
        cmd = [tool, "promote-decoder-suite-v1", "--bundle-runtime", host, "--output", output]
        for name in ("1", "2"):
            folder = self.root/name
            folder.mkdir()
            _, *reports = self.profile_trial(name)
            q, perf = reports[:2]
            for report in reports:
                report.update(host_sha256=sha(host), tokenizer_sha256=self.labels["tokenizer"])
                for item in report["identities"].values() if "identities" in report else [report["identity"]]:
                    item.update(checkpoint_sha256=name*64, graph_sha256=name*64)
                    for key in ("manifest_sha256", "worker_sha256", "weights_sha256"):
                        item[key] = self.perf["identity"][key]
            for field, report in zip(("vllm-answers", "vllm-perf", "sglang-answers", "sglang-perf"), reports):
                (folder/(field+".json.gz")).write_bytes(gzip.compress(json.dumps(report).encode()))
            trial = scored()
            setup = {key: perf[key] for key in ("hardware", "device_sha256", "host_sha256")}
            trial.update(setup)
            identity = perf["identity"]
            for artifact in trial["artifacts"].values():
                for key in ("worker_sha256", "weights_sha256", "session_mib", "direct_stream"):
                    artifact[key] = identity[key]
            trial["artifacts"]["fast"].update(manifest_sha256=identity["manifest_sha256"],
                                                graph_sha256=identity["plan_sha256"])
            for row in trial["runs"]:
                row.update(runtime=perf["runs"][0]["runtime"])
                if row["name"] == "fast":
                    row["next16_ns"] = [[90]*7 for _ in range(3)]
            raw = []
            for i in range(2):
                trial["runs"][0]["warmup_ns"] += 1
                raw.append(json.dumps(trial).encode())
                (folder/f"run-{i}.json.gz").write_bytes(gzip.compress(raw[-1]))
            policy = promotion.replay_policy(raw[0], raw[1:], 4, min_speedup=1)
            files = {"package/"+f: sha(source/"package"/f) for f in ("worker", "muxrt_model.json", "weights.bin")}
            receipt = dict(schema="decoder-pair-v1", host_sha256=sha(host), files=files,
                           sources=q["sources"], mappings=q["mappings"])
            record = dict(**setup, receipt=receipt, selection=policy,
                          labels_sha256=sha(labels), panel_sha256=q["panel_sha256"])
            (folder/"build.json").write_text(json.dumps(record))
            cmd.extend(["--workload", name, labels, folder, source])

        broken = subprocess.run([*cmd[:-1], self.root/"absent"], capture_output=True, timeout=10)
        self.assertEqual(broken.returncode, 2, broken.stderr)
        self.assertIn(b"absent", broken.stderr)
        self.assertFalse(output.exists())
        ok = subprocess.run(cmd, capture_output=True, timeout=10)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        report = json.loads(ok.stdout)
        self.assertEqual(set(report["policy_sha256"]), {"1", "2"})
        for name, digest in report["policy_sha256"].items():
            self.assertEqual(sha(output/name/"policy.json"), digest)
            self.assertEqual(sha(output/name/"bin/muxrt"), sha(host))
        self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)

    def install_stage_helper(self):
        helper = self.root/"libexec/muxrt-graph/stage-runtime-v1"
        helper.parent.mkdir(parents=True)
        helper.write_text("""#!/usr/bin/env python3
import hashlib, json, shutil, subprocess, sys
from pathlib import Path
stage = Path(sys.argv[1])
host = stage/"bin/muxrt"
host.parent.mkdir()
shutil.copy(Path(__file__).resolve().parents[2]/"bin/muxrt", host)
subprocess.run([host, "generate", stage], check=True)
files = {key: hashlib.sha256((stage/key).read_bytes()).hexdigest()
         for key in ("bin/muxrt", "policy.json", "text.json", "deploy.json")}
(stage/"runtime.json").write_text(json.dumps(dict(schema="decoder-runtime-v1", files=files)))
""")
        helper.chmod(0o755)

    def test_dual_reference_runtime_publication(self):
        import subprocess
        from axonmill.compilers.build_optimizer import build
        from axonmill.compilers.artifacts import sha

        tool = self.root/"optimizer"
        build(tool)
        source = self.text_source()
        host = self.root/"bin/muxrt"
        host.parent.mkdir()
        host.write_text('#!/bin/sh\nif test "$2" = --help; then echo generate; exit; fi\ntest "$1" = generate && test -f "$2/text.json" && test -f "$2/policy.json"\n')
        host.chmod(0o755)
        self.install_stage_helper()
        for name in ("bin/muxrt-cuda-probe", "LICENSE", "THIRD-PARTY-NOTICES.txt"):
            (self.root/name).write_text(name)
        _, *reports = self.profile_trial("x")
        (self.root/"labels").write_bytes(gzip.compress(json.dumps(self.labels).encode()))
        names = ["v-quality", "v-perf", "s-quality", "s-perf"]
        for name, report in zip(names, reports, strict=True):
            report.update(host_sha256=sha(host), tokenizer_sha256=self.labels["tokenizer"])
            for item in report["identities"].values() if "identities" in report else [report["identity"]]:
                for key in ("manifest_sha256", "worker_sha256", "weights_sha256"):
                    item[key] = self.perf["identity"][key]
            (self.root/name).write_text(json.dumps(report))
        cmd = [tool, "promote-decoder-v2", "--labels", "labels", "--candidate", "x",
               *names, "--bundle-runtime", host]
        out = self.root/"release"

        def invoke():
            return subprocess.run(cmd, cwd=self.root, capture_output=True, timeout=10)

        self.assertIn(b"requires --output", invoke().stderr)
        cmd.extend(["--deployment", "x", source, "--output", out])
        clean = host.read_bytes()
        host.write_bytes(b"changed")
        self.assertIn(b"runtime changed", invoke().stderr)
        self.assertFalse(out.exists())
        host.write_bytes(clean)
        text = source/"text.json"
        text.rename(source/"saved")
        self.assertIn(b"requires a deployment built with --text", invoke().stderr)
        self.assertFalse(out.exists())
        (source/"saved").rename(text)
        run = invoke()
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout)["selected"], "x")
        files = json.loads((out/"runtime.json").read_bytes())["files"]
        self.assertEqual(files["bin/muxrt"], sha(host))
        self.assertEqual(files["policy.json"], json.loads(run.stdout)["policy_sha256"])
        for name in ("policy.json", "deploy.json", "text.json"):
            self.assertEqual(files[name], sha(out/name))
        self.assertEqual(sha(source/"package/worker"), sha(out/"package/worker"))
        self.assertFalse((out/"package/extra").exists())

    def test_standalone_publication_and_rejection(self):
        from axonmill.compilers.build_optimizer import build
        import subprocess
        tool = self.root/"optimizer"
        build(tool)
        source = self.text_source()
        folder = source/"package"
        tokenizer = (source/"tokenizer.json").read_bytes()
        _, q, p = self.trial("x", self.perf["identity"]["manifest_sha256"])
        (self.root/"labels").write_bytes(gzip.compress(json.dumps(self.labels).encode()))
        (self.root/"perf").write_text(json.dumps(p))
        (self.root/"quality").write_text(json.dumps(q))
        def invoke(*options):
            return subprocess.run([tool, "promote-decoder-v1", "--labels", "labels",
                                   "--candidate", "x", "quality", "perf", "--deployment", "x", source,
                                   "--output", "release", *options], cwd=self.root, capture_output=True, timeout=10)
        out = self.root/"release"
        rejected = invoke("--max-session-mib", "3")
        self.assertEqual(rejected.returncode, 1, rejected.stderr)
        self.assertIsNone(json.loads(rejected.stdout)["selected"])
        self.assertFalse(out.exists())
        legacy = invoke()
        self.assertEqual(legacy.returncode, 2)
        self.assertIn(b"requires a new capture", legacy.stderr)
        self.assertFalse(out.exists())
        p["device_sha256"] = q["device_sha256"] = "b"*64
        placement = dict(cpu_placement="pair", launcher=[0, 1, 2], active=[0, 2], topology=[[0, 0], [0, 2]], stream_turns=16)
        q["placements"] = dict(onnx=placement, pt2=placement)
        for row in p["runs"]:
            if row["engine"] == "muxrt":
                row["runtime"] = placement
        for item in (p["identity"], *q["identities"].values()):
            item["plan_sha256"] = "e"*64
        (self.root/"perf").write_text(json.dumps(p))
        (self.root/"quality").write_text(json.dumps(q))
        (folder/"worker").write_bytes(b"changed")
        self.assertEqual(invoke().returncode, 2)
        self.assertFalse(out.exists())
        (folder/"worker").write_bytes(b"worker")
        policy = self.root/"selector"
        policy.write_text("""#!/usr/bin/env python3
import json, sys
message = json.load(sys.stdin)
row, = message["candidates"]
assert message["role"] == "select" and "request" not in message
assert row["peak_mib"] == 10 and row["correct"] == row["questions"] == 1
assert row["speedup"] == row["first_speedup"] == 1.1 and row["decode_speedup"] == 1.15
print(json.dumps({"version":1, "result":row["name"]}))
""")
        policy.chmod(0o700)
        run = invoke("--select-with", policy)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertTrue((out/"deploy.json").is_file())
        raw = (out/"policy.json").read_bytes()
        self.assertEqual(json.loads(run.stdout)["policy_sha256"], hashlib.sha256(raw).hexdigest())
        bound = json.loads(raw)
        self.assertEqual(bound["schema"], "graph-decoder-v1")
        self.assertEqual(bound["max_session_mib"], 4)
        self.assertEqual(bound["artifact"]["graph_sha256"], "e"*64)
        self.assertEqual(bound["artifact"]["manifest_sha256"], p["identity"]["manifest_sha256"])
        self.assertEqual(bound["device_sha256"], "b"*64)
        expected = dict(cpu_placement="pair", turns=16)
        self.assertEqual(bound["artifact"]["direct_stream"], expected)
        self.assertEqual(json.loads((out/"deploy.json").read_bytes())["direct_stream"], expected)
        self.assertEqual((out/"tokenizer.json").read_bytes(), tokenizer)
        self.assertEqual(json.loads((out/"text.json").read_bytes()), json.loads((source/"text.json").read_bytes()))
        self.assertEqual(sorted(p.name for p in (out/"package").iterdir()), ["muxrt_model.json", "weights.bin", "worker"])
        self.assertEqual(invoke().returncode, 2)
