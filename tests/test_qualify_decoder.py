from copy import deepcopy
import unittest

from axonmill.compilers.qualify_decoder import qualify, qualify_both


class QualificationTest(unittest.TestCase):
    def setUp(self):
        h = "a"*64
        self.labels = dict(prefix=h, tokenizer=h, letters=dict(A=1, B=2),
                           rows=[dict(id=0, answer="A", choices=2, subject="math")])
        shared = dict(capacity=640, tokenizer_sha256=h, host_sha256=h, sdk_sha256=h, hardware="GPU")
        fused = dict(verified_parameters=3, graph_sha256=h, config_sha256=h, worker_sha256=h,
                     weights_sha256=h, checkpoint_sha256=h, manifest_sha256=h,
                     graph_without_prefill_rows_sha256=h, prefill_rows=512)
        plain = dict(fused, graph_sha256="b"*64, manifest_sha256="c"*64)
        runtime = dict(dtype="torch.bfloat16", kv_dtype="torch.bfloat16", head_dtype="torch.bfloat16",
                       max_len=640, max_tokens=1, temperature=0, ignore_eos=True, prefix=False,
                       sequences=1, tp=1, pp=1, dp=1, speculative=False, quantization=None, eager=False,
                       reduction=dict(bf16_reduced=False), capture_sizes=[1, 16, 128, 512], blocks=41, block_size=16)
        self.quality = dict(**shared, panel_sha256=h, orders=["forward", "reverse"],
                            reference=dict(version="v1", runtime=runtime), identities=dict(plain=plain, fused=fused),
                            answers=dict(plain=[1], fused=[1], vllm=[1]))
        runs = []
        for engine in ("muxrt", "vllm", "vllm", "muxrt"):
            native = engine == "muxrt"
            samples = [dict(case=i, length=(16, 128, 512)[i % 3], ids=[1 if native else 2]*16,
                            first_ms=10 if native else 11, remaining_ms=20 if native else 23)
                       for i in range(6, 30)]
            runs.append(dict(engine=engine, samples=samples, peak_mib=10,
                             runtime=None if native else dict(version="v1", runtime=dict(runtime, max_tokens=16))))
        self.perf = dict(**shared, runs=runs, identity=deepcopy(fused), generated=16, nvml_poll_ms=10,
                         seed=2901, prompts_sha256=h)

    def paired(self):
        q, p = self.quality, self.perf
        q.update(comparison="frontends-v1", sources=dict(onnx="a"*64, pt2="b"*64),
                 mappings=dict(onnx="c"*64, pt2="d"*64),
                 identities={k: deepcopy(p["identity"]) for k in ("onnx", "pt2")},
                 answers=dict(onnx=[1], pt2=[1], vllm=[1]))
        other, timing = deepcopy(q), deepcopy(p)
        other["reference_engine"] = timing["reference_engine"] = "sglang"
        other["answers"]["sglang"] = other["answers"].pop("vllm")
        cfg = other["reference"]["runtime"]
        for key in ("blocks", "tp", "pp", "dp", "capture_sizes", "reduction"):
            del cfg[key]
        cfg.update(capacity=672, world_size=1, skip_tokenizer=True, stream_interval=1,
                   bf16_reduced=False, attention="example")
        for run in timing["runs"][1:3]:
            run.update(engine="sglang", runtime=dict(version="v1", runtime=dict(cfg, max_tokens=16)))
        return q, p, other, timing

    def test_suite_keeps_individual_failures_and_requires_distinct_graphs(self):
        from axonmill.compilers.decoder_suite import evaluate
        pair = self.paired()
        labels = dict(self.labels, data="e"*64)
        for report in pair:
            report["device_sha256"] = "f"*64
            for item in report["identities"].values() if "identities" in report else [report["identity"]]:
                item["plan_sha256"] = "d"*64
        other = deepcopy(pair)
        inputs = [("one", labels, *pair), ("two", labels, *other)]
        with self.assertRaisesRegex(ValueError, "different checkpoints"):
            evaluate(inputs)
        for report in other:
            for item in report["identities"].values() if "identities" in report else [report["identity"]]:
                item.update(checkpoint_sha256="b"*64, graph_sha256="c"*64)
        self.assertTrue(evaluate(inputs)["passed"])
        for run in other[1]["runs"][1:3]:
            for sample in run["samples"]:
                sample["remaining_ms"] = 15
        result = evaluate(inputs)
        self.assertFalse(result["passed"])
        self.assertEqual(result["shared_failures"]["vllm"], [])
        pair[1]["runs"][1]["samples"] = deepcopy(other[1]["runs"][1]["samples"])
        self.assertIn("decode_speedup@512", evaluate(inputs)["shared_failures"]["vllm"])
        for report in other:
            report["device_sha256"] = "e"*64
        with self.assertRaisesRegex(ValueError, "different engine"):
            evaluate(inputs)

    def test_each_peer_has_its_own_first_difference(self):
        from axonmill.compilers.qualify_decoder import divergence
        q, p, other, timing = self.paired()
        for run in timing["runs"][1:3]:
            run["samples"][0]["ids"][:3] = [1, 1, 1]
        other["answers"]["pt2"] = [2]
        self.assertEqual(divergence(self.labels, q, p)["generations"][0]["phase"], "prefill")
        report = divergence(self.labels, other, timing)
        self.assertEqual(report["generations"][0], dict(case=6, length=16, consumed=19,
                         prefix=[1, 1, 1], step=3, phase="decode", tokens=dict(muxrt=1, sglang=2)))
        self.assertEqual(report["choices"][0]["lost"], ["pt2"])

    def test_common_history_only(self):
        from axonmill.compilers.decoder_drift import diagnose
        q, p, other, timing = self.paired()
        for a in (q, other):
            a["answers"].update(onnx=[2], pt2=[2])
        other["answers"]["sglang"] = [2]
        for perf in (p, timing):
            for run in perf["runs"][1:3]:
                run["samples"][0]["ids"][:2] = [1, 1]
        for run in timing["runs"][1:3]:
            run["samples"][0]["ids"][2] = 3
        report = diagnose(self.labels, q, p, other, timing)
        self.assertFalse(report["qualification_passed"])
        self.assertEqual(report["choices"][0]["lost"], ["vllm"])
        self.assertEqual(report["generations"][0], dict(case=6, length=16, step=2,
                         prefix=[1, 1], tokens=dict(muxrt=1, vllm=2, sglang=3)))
        self.assertEqual(report, diagnose(self.labels, other, timing, q, p))
        for a in (q, other):
            a["answers"]["onnx"] = [1]
        with self.assertRaisesRegex(ValueError, "frontend divergence"):
            diagnose(self.labels, q, p, other, timing)

    def test_split_trace_binds_scores_and_keeps_changed_winners(self):
        from axonmill.compilers.decoder_drift import split_drift
        q, *_ = self.paired()
        top = [[i, 8-i] for i in range(1, 9)]
        top[1][1] = top[0][1]
        split = [[2, 8], top[0], *top[2:]]
        trace = dict(answers_sha256="c"*64, panel_sha256=q["panel_sha256"],
                     identity=dict(q["identities"]["onnx"], worker_sha256="e"*64),
                     host_sha256="a"*64, rows=[dict(length=17, whole=top, split=split)])
        result = split_drift(self.labels, q, trace, "c"*64)
        for field in ("ties", "winner_changes", "top8_changes"):
            self.assertEqual(result[field], [0])
        for bad in (dict(trace, answers_sha256="b"*64), dict(trace, rows=[]),
                    dict(trace, identity=dict(trace["identity"], weights_sha256="e"*64))):
            with self.assertRaises(ValueError):
                split_drift(self.labels, q, bad, "c"*64)
        trace["rows"][0]["whole"] = split
        with self.assertRaisesRegex(ValueError, "greedy output"):
            split_drift(self.labels, q, trace, "c"*64)

    def test_full_panel_counts_shared_misses_and_unrestricted_tokens(self):
        from axonmill.compilers.decoder_drift import compare_panel
        labels = dict(letters=dict(A=1, B=2), rows=[dict(answer=c) for c in "ABA"])
        engines = dict(muxrt=[1, 77, 2], vllm=[1, 77, 2], sglang=[1, 77, 1])
        control = [88, 2, 99]
        result = compare_panel(labels, engines, control)
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["ids"], control)
        self.assertEqual(result["engines"]["muxrt"], dict(
            correct=1, missed_by_control=[0], missed_by_engine=[1], different=3))
        self.assertEqual(result["engines"]["sglang"]["missed_by_control"], [0, 2])
        with self.assertRaises(ValueError):
            compare_panel(labels, engines, control[:-1])
        with self.assertRaises(ValueError):
            compare_panel(labels, dict(muxrt=[1]), control)

    def test_replay_binds_question_order_and_bytes(self):
        import hashlib
        from axonmill.compilers.decoder_drift import verify_panel
        raw = b'{"rows":[{"id":1}]}'
        with self.assertRaisesRegex(ValueError, "different panel"):
            verify_panel(raw, self.labels)
        self.labels["prefix"] = hashlib.sha256(raw).hexdigest()
        with self.assertRaisesRegex(ValueError, "question order"):
            verify_panel(raw, self.labels)

    def test_two_reference_promotion(self):
        from axonmill.compilers.promotion import select
        self.perf["identity"]["session_mib"] = 4
        q, p, other, timing = self.paired()
        trials = [("dual", q, p, other, timing)]
        report = select(self.labels, trials)
        self.assertEqual(report["selected"], "dual")
        self.assertEqual(report["references"], ["vllm", "sglang"])
        self.assertEqual(report["schema"], "decoder-promotion-v2")
        for sample in timing["runs"][2]["samples"]:
            sample["remaining_ms"] = 19
        report = select(self.labels, trials, selector=self.fail)
        self.assertIsNone(report["selected"])
        self.assertIn("sglang/decode_speedup@16", report["trials"]["dual"]["failures"])
        self.assertEqual(report["trials"]["dual"]["worst_speedup"]["decode"], 0.95)

    def test_device_and_physical_plan_are_bound_across_references(self):
        from axonmill.compilers.promotion import deployment_policy, select
        self.perf["identity"].update(session_mib=4, plan_sha256="f"*64)
        q, p, other, timing = self.paired()
        for item in (q, p, other, timing):
            item["device_sha256"] = "b"*64
        report = select(self.labels, [("dual", q, p, other, timing)], budget=9)
        policy = deployment_policy(p, report)
        self.assertEqual(policy["max_session_mib"], 9)
        self.assertEqual(policy["artifact"]["graph_sha256"], "f"*64)
        self.assertEqual(policy["device_sha256"], "b"*64)
        with self.assertRaisesRegex(ValueError, "different measured winner"):
            deployment_policy(dict(p, identity=dict(p["identity"], manifest_sha256="0"*64)), report)
        with self.assertRaisesRegex(ValueError, "rejected"):
            deployment_policy(p, dict(report, selected=None))
        for pair in ((q,), (q, p), (other, timing)):
            for item in pair:
                item["device_sha256"] = "e"*64
            with self.assertRaises(ValueError):
                qualify_both(self.labels, q, p, other, timing)
            for item in pair:
                item["device_sha256"] = "b"*64
        for item in (q, p, other, timing):
            item.pop("device_sha256")
        with self.assertRaisesRegex(ValueError, "invalid digest"):
            qualify_both(self.labels, q, p, other, timing)

    def test_two_reference_binding(self):
        q, p, other, timing = self.paired()
        self.assertTrue(qualify_both(self.labels, q, p, other, timing)["passed"])
        for left, right in ((other, p), (q, timing), (q, p)):
            with self.assertRaises(ValueError):
                qualify_both(self.labels, q, p, left, right)
        timing["runs"][0]["samples"][0]["ids"][0] = 3
        timing["runs"][3]["samples"][0]["ids"][0] = 3
        with self.assertRaisesRegex(ValueError, "changed across"):
            qualify_both(self.labels, q, p, other, timing)
        other["reference"]["runtime"]["speculative"] = True
        with self.assertRaises(ValueError):
            qualify(self.labels, other, timing)

    def test_identical_frontend_deployment_and_retention(self):
        q = self.quality
        q.update(comparison="frontends-v1", sources=dict(onnx="a"*64, pt2="b"*64),
                 mappings=dict(onnx="c"*64, pt2="d"*64),
                 identities={k: deepcopy(self.perf["identity"]) for k in ("onnx", "pt2")},
                 answers=dict(onnx=[1], pt2=[1], vllm=[1]))
        self.assertTrue(qualify(self.labels, q, self.perf)["passed"])
        for field in ("sources", "mappings"):
            bad = deepcopy(q)
            bad[field]["pt2"] = bad[field]["onnx"]
            with self.assertRaisesRegex(ValueError, "frontend evidence"):
                qualify(self.labels, bad, self.perf)
        bad = deepcopy(q)
        bad["identities"]["onnx"]["worker_sha256"] = "b"*64
        with self.assertRaisesRegex(ValueError, "frontend deployments"):
            qualify(self.labels, bad, self.perf)
        self.labels["rows"].append(dict(id=1, answer="A", choices=2, subject="math"))
        q["answers"] = dict(onnx=[2, 1], pt2=[2, 1], vllm=[1, 2])
        self.assertEqual(qualify(self.labels, q, self.perf)["failures"], ["lost_reference_answers"])
        q["answers"]["onnx"] = [1, 2]
        self.assertIn("frontend_ids_equal", qualify(self.labels, q, self.perf)["failures"])

    def test_fusion_cannot_trade_correct_answers_for_higher_score(self):
        self.labels["rows"].extend(dict(id=i, answer="A", choices=2, subject="math") for i in (1, 2))
        self.quality["answers"] = dict(plain=[2, 1, 1], fused=[2, 1, 1], vllm=[1, 2, 2])
        result = qualify(self.labels, self.quality, self.perf)
        self.assertFalse(result["passed"])
        self.assertEqual(result["failures"], ["lost_reference_answers"])

    def test_thresholds_and_recomputation(self):
        self.assertTrue(qualify(self.labels, self.quality, self.perf)["passed"])
        self.perf["medians"] = {"first_speedup": 99}
        self.perf["runs"][0]["peak_mib"] = 11
        for run in self.perf["runs"][1:3]:
            for row in run["samples"]:
                if row["length"] == 512:
                    row.update(first_ms=9.999, remaining_ms=19.999)
        self.quality["answers"]["fused"] = [2]
        result = qualify(self.labels, self.quality, self.perf)
        self.assertFalse(result["passed"])
        self.assertCountEqual(result["failures"], ["fusion_ids_equal", "no_score_drop_vs_vllm", "lost_reference_answers",
                                                   "peak_mib", "first_speedup@512", "decode_speedup@512"])

    def test_equal_rates_pass_at_every_length(self):
        for run in self.perf["runs"]:
            for row in run["samples"]:
                row.update(first_ms=10, remaining_ms=20)
        result = qualify(self.labels, self.quality, self.perf)
        self.assertTrue(result["passed"])
        self.assertEqual(result["policy"], "decoder-parity-v3")
        for run in self.perf["runs"][::3]:
            for row in run["samples"]:
                if row["length"] == 128:
                    row.update(first_ms=10.00001, remaining_ms=1)
        self.assertEqual(qualify(self.labels, self.quality, self.perf)["failures"], ["first_speedup@128"])

    def test_pooled_win_does_not_hide_either_launch_order(self):
        for phase, field in (("first", "first_ms"), ("decode", "remaining_ms")):
            for index, order in ((0, "muxrt_first"), (3, "vllm_first")):
                perf = deepcopy(self.perf)
                perf["by_order"] = {"fabricated": True}
                for i in (0, 3):
                    for row in perf["runs"][i]["samples"]:
                        if row["length"] == 16:
                            row[field] = (12 if phase == "first" else 24) if i == index else 1
                result = qualify(self.labels, self.quality, perf)
                metric = phase+"_speedup"
                item = result["by_prompt_tokens"]["16"]
                self.assertGreater(item[metric], 1)
                self.assertLess(item["by_order"][order][metric], 1)
                self.assertEqual(result["failures"], [metric+"@16"])
                self.assertFalse(result["passed"])

    def test_unmatched_reports(self):
        for path, value in [(("identity", "manifest_sha256"), "e"*64), (("sdk_sha256",), "f"*64),
                            (("capacity",), 528), (("runs", 1, "runtime", "runtime", "speculative"), True),
                            (("runs", 2, "runtime", "version"), "v2"), (("prompts_sha256",), ""),
                            (("runs", 0, "samples", 0, "remaining_ms"), float("nan"))]:
            perf = deepcopy(self.perf)
            obj = perf
            for part in path[:-1]:
                obj = obj[part]
            obj[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                qualify(self.labels, self.quality, perf)

    def test_placement_must_match_across_probes(self):
        config = dict(cpu_placement="compact", launcher=[0, 1], active=[0])
        self.quality["placements"] = dict(plain=config, fused=config)
        with self.assertRaisesRegex(ValueError, "placement"):
            qualify(self.labels, self.quality, self.perf)
        for run in self.perf["runs"][::3]:
            run["runtime"] = dict(config)
        self.assertTrue(qualify(self.labels, self.quality, self.perf)["passed"])
        for invalid in (False, 0, 2, 17, 1.0):
            self.perf["runs"][0]["runtime"]["stream_turns"] = invalid
            with self.assertRaisesRegex(ValueError, "stream turns"):
                qualify(self.labels, self.quality, self.perf)
        self.perf["runs"][0]["runtime"].pop("stream_turns")
        self.perf["runs"][0]["runtime"]["cpu_placement"] = "pair"
        with self.assertRaisesRegex(ValueError, "placement"):
            qualify(self.labels, self.quality, self.perf)

    def test_missing_cases(self):
        for run in self.perf["runs"]:
            run["samples"].pop()
        with self.assertRaises(ValueError):
            qualify(self.labels, self.quality, self.perf)
