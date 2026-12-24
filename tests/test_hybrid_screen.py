import hashlib
import json
import unittest

from axonmill.compilers.hybrid_screen import check_holdout, paired_shortlist, shortlist


class PolicyScreenTests(unittest.TestCase):
    def setUp(self):
        self.q = json.dumps(dict(tokenizer="a"*64, letters={"A": 1, "B": 2},
                                 rows=[dict(id=i, answer="A") for i in range(384)])).encode()
        self.panel = dict(options=dict(max_tokens=16), local_source_sha256={"tokenizer.json": "a"*64},
                          samples=[dict(prompt=[1]*length, warmup=i < 2)
                                   for i in range(10) for length in (16, 128, 512)])
        self.t = json.dumps(self.panel).encode()

    def capture(self, correct=(0,)):
        def trial():
            return [dict(arrival_ns=list(range(1, 17)), ids=[2]*16, token_logprobs=[-1.]*16)
                    for _ in range(30)]
        return dict(tokenizer="a"*64, before=[0]*3, after=[0]*3, first=trial(), repeat=trial(),
                    quality_sha=hashlib.sha256(self.q).hexdigest(), timing_sha=hashlib.sha256(self.t).hexdigest(),
                    rows=[dict(id=i, answer=1, token=t, reverse=t, score=-1., reverse_score=-1.)
                          for i in range(384) for t in [1 if i in correct else 2]])

    def compare(self, *runs, history=None, peer=None):
        return shortlist(self.q, self.t, peer or self.capture(), [history or self.capture()],
                         {"scalar": [self.capture()], "matrix": runs})

    def test_replay_only(self):
        result = self.compare(self.capture((0, 1)), self.capture((0, 1)), peer=self.capture((1,)))
        self.assertEqual(result["replay"], ["matrix"])
        self.assertEqual(result["policies"]["matrix"]["status"], "needs_full_replay")

    def test_composite_policy_has_no_alias(self):
        policy = "delta=ffn-matrix,gqa=mixer-matrix"
        captures = {"scalar": [self.capture()], policy: [self.capture((0, 1))]}
        report = shortlist(self.q, self.t, self.capture(), [self.capture()], captures)
        self.assertIn(policy, report["replay"])
        for alias in ("delta=scalar,gqa=scalar", "gqa=mixer-matrix,delta=ffn-matrix"):
            with self.assertRaises(ValueError):
                shortlist(self.q, self.t, self.capture(), [self.capture()],
                          {**captures, alias: [self.capture()]})

    def test_gains_do_not_offset_losses(self):
        result = self.compare(self.capture((2, 3, 4)), peer=self.capture((2,)), history=self.capture((1,)))
        self.assertEqual(result["replay"], [])
        self.assertEqual(result["shared_peer_losses"], [1])
        run = result["policies"]["matrix"]["captures"][0]
        self.assertEqual((run["correct"], run["lost_control"], run["lost_peer"]), (3, [0], [1]))

    def test_both_stages_both_rounds(self):
        run = self.capture()
        for i in range(6, 30, 3):
            run["first"][i]["arrival_ns"] = list(range(2, 18))
            run["repeat"][i+2]["arrival_ns"][-1] += 1
        run["first"][1]["arrival_ns"] = list(range(100, 116))
        report = self.compare(self.capture(), run)["policies"]["matrix"]
        self.assertEqual(report["status"], "rejected")
        self.assertEqual(report["captures"][1]["slower"], ["first/16/first_token", "repeat/512/decode15"])

    def test_instability(self):
        plan = self.compare(self.capture(), self.capture((0, 2)))["policies"]["matrix"]
        self.assertFalse(plan["matching_outputs"])
        self.assertEqual(plan["status"], "rejected")
        for role in ("peer", "history"):
            run = self.capture()
            run["rows"][1]["score"] = -2.
            self.assertEqual(self.compare(self.capture(), **{role: run})["replay"], [])

    def test_invalid_captures(self):
        for times in ([1]*16, [0]+list(range(1, 16)), [1, 2], [True]*16, list(range(16, 0, -1))):
            bad = self.capture()
            bad["first"][0]["arrival_ns"] = times
            with self.assertRaises(ValueError):
                self.compare(bad)
        for broken in ({"timing_sha": "bad"}, {"before": [0, 1, 0]}, {"tokenizer": "bad"}):
            with self.assertRaises(ValueError):
                self.compare(dict(self.capture(), **broken))
        for plans in ({"unknown": [self.capture()]}, {"scalar": []},
                      {"scalar": [self.capture(), self.capture((1,))]}):
            with self.assertRaises(ValueError):
                shortlist(self.q, self.t, self.capture(), [self.capture()], plans)

    def pair(self, rounding, offset=0):
        files = {"tokenizer.json": "a"*64, "config.json": "b"*64, "model.safetensors": "c"*64}
        manifest = dict(exports={"decoder.pt2": "d"*64, "decoder.onnx": "e"*64},
                        checkpoints=dict(pt2=files, onnx=files.copy()),
                        execution=dict(prefill_tail="matrix", rounding=rounding))
        runs = [self.capture(), self.capture()]
        for i, run in enumerate(runs, offset+2):
            run["first"][0]["arrival_ns"] = list(range(i, i+16))
        return "matrix", rounding, manifest, *runs

    def paired(self, *pairs):
        return paired_shortlist(self.q, self.t, self.capture(), [self.capture()], self.capture(), pairs)

    def test_selection_retains_original_even_when_both_engines_missed_it(self):
        source = dict(panel_sha256=hashlib.sha256(self.q).hexdigest(), tokenizer="a"*64,
                      checkpoint_sha256="d"*64, samples=self.capture((0, 7))["rows"])
        policies = {"scalar": [self.capture()], "matrix": [self.capture((0, 1, 2))],
                    "delta-matrix": [self.capture((0, 7))]}
        result = shortlist(self.q, self.t, self.capture(), [self.capture()], policies,
                           development_source=source)
        self.assertEqual(result["replay"], ["delta-matrix"])
        self.assertEqual(result["source_correct"], 2)
        self.assertEqual(result["shared_source_losses"], [])
        metric = result["policies"]["matrix"]["captures"][0]
        self.assertEqual(metric["lost_source"], [7])
        self.assertEqual(metric["lost_any"], [7])
        pair = self.pair("graph")
        self.assertEqual(self.paired(pair)["replay"], ["graph:matrix"])
        result = paired_shortlist(self.q, self.t, self.capture(), [self.capture()], self.capture(),
                                  [pair], development_source=source)
        self.assertEqual(result["replay"], [])
        self.assertEqual([x["lost_source"] for x in result["policies"]["graph:matrix"]["captures"]],
                         [[7], [7]])
        self.assertEqual(result["shared_source_losses"], [7])
        for bad in (dict(checkpoint_sha256="bad"), dict(panel_sha256="a"*64),
                    dict(samples=source["samples"][:-1])):
            with self.assertRaises(ValueError):
                shortlist(self.q, self.t, self.capture(), [self.capture()], policies,
                          development_source={**source, **bad})

    def test_holdout_only_removes_pairs_and_accounts_for_each_reference(self):
        pair = self.pair("graph")
        result = self.paired(pair)
        dev = json.dumps(dict(data="data", tokenizer="a"*64, rows=[dict(id=400, tokens=[400])])).encode()
        result["quality_sha"] = hashlib.sha256(dev).hexdigest()
        panel = json.loads(self.q)
        panel["data"] = "data"
        for row in panel["rows"]:
            row["tokens"] = [row["id"]]
        raw = json.dumps(panel).encode()
        digest = hashlib.sha256(raw).hexdigest()
        direct = self.capture((0, 1))
        first, second = pair[-2:]
        for report in direct, first, second:
            report["quality_sha"] = digest
        source = dict(panel_sha256=digest, tokenizer=panel["tokenizer"],
                      samples=self.capture((0, 2))["rows"])

        def run():
            return check_holdout(result, dev, self.t, raw, source, direct,
                                 pair[2], [first, second])

        for report in first, second:
            for i in (1, 2):
                report["rows"][i].update(token=1, reverse=1)
        self.assertEqual(run()["replay"], ["graph:matrix"])
        for report in first, second:
            for i in (1, 2):
                report["rows"][i].update(token=2, reverse=2)
            for i in (3, 4, 5):
                report["rows"][i].update(token=1, reverse=1)
        self.assertEqual(run()["replay"], [])
        held = result["policies"]["graph:matrix"]["holdout"]
        self.assertTrue(held["rejected"])
        self.assertEqual(held["captures"]["onnx"]["lost_source"], [2])
        self.assertEqual(held["captures"]["pt2"]["lost_direct"], [1])
        with self.assertRaisesRegex(ValueError, "overlaps"):
            check_holdout(result, raw, self.t, raw, source, direct, pair[2], [first, second])
        with self.assertRaisesRegex(ValueError, "different holdout|different or incomplete"):
            run_source = dict(source, panel_sha256="f"*64)
            check_holdout(result, dev, self.t, raw, run_source, direct, pair[2], [first, second])
        result["checkpoint_sha256"] = "d"*64
        with self.assertRaisesRegex(ValueError, "different source checkpoint"):
            run()
        source["checkpoint_sha256"] = "d"*64
        pair[2]["execution"]["rounding"] = "native"
        with self.assertRaisesRegex(ValueError, "changed the selected checkpoint"):
            run()

    def test_pair_requires_both_frontends_and_keeps_rounding_separate(self):
        native, graph = self.pair("native"), self.pair("graph", 2)
        native[-1]["rows"][0].update(token=2, reverse=2)
        result = self.paired(native, graph)
        self.assertEqual(result["replay"], ["graph:matrix"])
        self.assertEqual(result["policies"]["scalar"]["status"], "control_only")
        failed = result["policies"]["matrix"]
        self.assertFalse(failed["matching_outputs"])
        self.assertEqual([r["frontend"] for r in failed["captures"]], ["pt2", "onnx"])
        self.assertEqual(failed["captures"][1]["lost_peer"], [0])
        self.assertTrue(result["policies"]["graph:matrix"]["build"]["declared"])

    def test_pair_rejects_invalid_identity(self):
        pair = self.pair("graph")
        for invalid in [(), (pair, pair), ((*pair[:3], pair[3], pair[3]),),
                        ((pair[0], "native", *pair[2:]),)]:
            with self.assertRaises(ValueError):
                self.paired(*invalid)
        for name in ("config.json", "tokenizer.json", "model.safetensors"):
            native = self.pair("native", 2)
            native[2]["checkpoints"]["onnx"][name] = "f"*64
            with self.assertRaises(ValueError):
                self.paired(pair, native)
        for name in ("tokenizer.json", "model.safetensors"):
            native = self.pair("native", 2)
            for files in native[2]["checkpoints"].values():
                files[name] = "f"*64
            with self.assertRaises(ValueError):
                self.paired(pair, native)

    def test_pair_cli_binds_each_raw_capture_even_when_compressed(self):
        import gzip
        import io
        import tempfile
        from contextlib import redirect_stderr, redirect_stdout
        from pathlib import Path
        from axonmill.compilers.hybrid_screen import main

        mode, rounding, build, first, second = self.pair("graph")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def write(name, data):
                path = root / name
                path.write_bytes(data)
                return str(path)

            pt, on = (json.dumps(r).encode() for r in (first, second))
            build["captures"] = dict(pt2=hashlib.sha256(pt).hexdigest(), onnx=hashlib.sha256(on).hexdigest())
            common = write("sample", json.dumps(self.capture()).encode())
            args = [write("q", self.q), write("t", self.t), "--peer", common, "--history", common,
                    "--policy", "scalar", common, "--pair", mode, rounding,
                    write("manifest", json.dumps(build).encode()),
                    write("pt2.gz", gzip.compress(pt)), write("onnx", on)]
            with redirect_stdout(io.StringIO()) as result:
                self.assertEqual(main(args), 0)
            self.assertEqual(json.loads(result.getvalue())["replay"], ["graph:matrix"])
            args[-2:] = reversed(args[-2:])
            with redirect_stderr(io.StringIO()) as log, self.assertRaises(SystemExit) as caught:
                main(args)
            self.assertEqual(caught.exception.code, 2)
            self.assertIn("capture hash", log.getvalue())

    def test_process_alternation_uses_adjacent_reference_and_joint_retention(self):
        import tempfile
        from pathlib import Path
        from axonmill.compilers.hybrid_screen import alternating

        _, _, build, pt2, onnx = self.pair("graph")
        _, _, _, left, right = self.pair("graph", 4)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def save(name, data):
                raw = json.dumps(data).encode()
                (root / name).write_bytes(raw)
                return hashlib.sha256(raw).hexdigest()

            for kind in ("pt2", "onnx"):
                (root / kind).mkdir()
                (root / kind / "peer.identity").write_text("peer")
            build["captures"] = dict(pt2=save("pt2.json", pt2), onnx=save("onnx.json", onnx))
            save("build.json", build)
            save("weights.json", dict(graph_sha256="c"*64))

            def evaluate():
                save("comparison.json", dict(reference_sha256={
                    "pt2": save("pt2/peer.json", left), "onnx": save("onnx/peer.json", right)}))
                return alternating(self.q, self.t, self.capture(), [self.capture()], root)

            self.assertEqual(evaluate()["replay"], ["graph:matrix"])
            # Drift alone rejects a run, even when neither choice was correct.
            right["rows"][1]["reverse"] = 3
            report = evaluate()
            self.assertEqual(report["replay"], [])
            self.assertEqual(report["captures"][0]["drift"]["other_reference"]["choice_changes"], [1])
            self.assertEqual(report["captures"][1]["drift"]["peer"]["choice_changes"], [1])
            right["rows"][1]["reverse"] = 1
            self.assertEqual([m["lost_peer"] for m in evaluate()["captures"]], [[1], [1]])
            right["rows"][1]["reverse"] = 2
            import gzip
            plain = root / "pt2.json"
            archive = root / "pt2.json.gz"
            archive.write_bytes(gzip.compress(plain.read_bytes()))
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                evaluate()
            plain.unlink()
            self.assertEqual(evaluate()["replay"], ["graph:matrix"])
            archive.write_bytes(gzip.compress(b"{}"))
            with self.assertRaisesRegex(ValueError, "capture hash"):
                evaluate()
            archive.unlink()
            save("pt2.json", pt2)
            for i in range(8, 30, 3):
                right["repeat"][i]["arrival_ns"] = [1, *range(1, 16)]
            report = evaluate()
            self.assertEqual(report["replay"], [])
            self.assertEqual([m["slower"] for m in report["captures"]], [[], ["repeat/512/decode15"]])
            right["rows"][1].update(token=1, reverse=1)
            report = evaluate()
            self.assertFalse(report["matching_references"])
            self.assertEqual([m["lost_peer"] for m in report["captures"]], [[1], [1]])
            right["first"] = left["first"]
            right["repeat"] = left["repeat"]
            with self.assertRaisesRegex(ValueError, "reused timing"):
                evaluate()
            save("pt2.json", onnx)
            with self.assertRaisesRegex(ValueError, "capture hash"):
                evaluate()

    def test_alternating_holdout_requires_one_policy_and_distinct_captures(self):
        from unittest.mock import patch
        from axonmill.compilers.hybrid_screen import alternating

        def panel(offset):
            data = json.loads(self.q)
            data["data"] = "test"
            for row in data["rows"]:
                row["id"] += offset
                row["tokens"] = [row["id"]]
            return json.dumps(data).encode()

        def capture(offset, stamp):
            run = self.capture()
            run["quality_sha"] = hashlib.sha256(panel(offset)).hexdigest()
            for row in run["rows"]:
                row["id"] += offset
            run["first"][0]["arrival_ns"] = list(range(stamp, stamp+16))
            return run

        def inputs(offset, stamp):
            runs = [capture(offset, i) for i in range(stamp, stamp+4)]
            return "matrix", {}, b"peer", runs[:2], runs[2:]

        dev, held = inputs(0, 2), inputs(400, 6)
        direct = capture(400, 10)
        source = dict(panel_sha256=direct["quality_sha"], tokenizer=direct["tokenizer"], checkpoint_sha256="b"*64,
                      samples=direct["rows"])
        original = dict(source, panel_sha256=dev[3][0]["quality_sha"], samples=self.capture()["rows"])

        def check(other=held, reference=original, history=()):
            with patch("axonmill.compilers.hybrid_screen._alternating_inputs", side_effect=[dev, other]):
                return alternating(panel(0), self.t, capture(0, 11), [capture(0, 12)], "dev",
                                   holdout=(panel(400), source, direct, "held"), development_source=reference,
                                   holdout_history=history)

        self.assertEqual(check()["replay"], ["matrix"])
        archive = capture(400, 13)
        archive["rows"][5].update(token=1, reverse=1)
        reviewed = check(history=[archive])
        self.assertEqual(reviewed["replay"], [])
        self.assertEqual(reviewed["captures"], check()["captures"])
        for metric in reviewed["holdout"]["captures"]:
            self.assertEqual(metric["lost_any"], [405])
            self.assertEqual(metric["slower"], [])
        with self.assertRaisesRegex(ValueError, "reused timing"):
            check(history=[archive, archive])
        with self.assertRaises(ValueError):
            check(history=[capture(0, 13)])
        with self.assertRaisesRegex(ValueError, "development source"):
            check(reference=None)
        with self.assertRaisesRegex(ValueError, "checkpoint manifests"):
            check(reference=dict(original, checkpoint_sha256="c"*64))
        with self.assertRaisesRegex(ValueError, "incomplete source"):
            check(reference=source)
        original["samples"][7]["token"] = 1
        rejected = check()
        self.assertEqual(rejected["replay"], [])
        for metric in rejected["captures"]:
            self.assertEqual(metric["lost_source"], [7])
            self.assertEqual(metric["lost_peer"], [])
        original["samples"][7]["token"] = 2
        with self.assertRaisesRegex(ValueError, "changed policy"):
            check(("scalar", *held[1:]))
        with self.assertRaisesRegex(ValueError, "reused timing"):
            check(inputs(400, 5))
        held[4][1]["rows"][2]["reverse"] = 1
        report = check()
        self.assertEqual(report["replay"], [])
        self.assertEqual(report["holdout"]["captures"][0]["lost_peer"], [402])
        self.assertEqual(report["holdout"]["captures"][0]["lost_any"], [402])
        held[4][1]["rows"][2]["reverse"] = 2
        direct["rows"][3].update(token=1, reverse=1)
        self.assertEqual(check()["holdout"]["captures"][0]["lost_any"], [403])
        report = check()
        self.assertEqual(report["replay"], [])
        self.assertTrue(report["holdout"]["controls"]["rejected"])
        held[3][0]["rows"][0]["reverse"] = 2
        with self.assertRaisesRegex(ValueError, "unstable answer"):
            check()
