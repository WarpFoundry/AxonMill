from copy import deepcopy
import unittest

from axonmill.compilers.compare_workers import bind_activity, bind_prefill, bind_switch_control, compare, compare_executors, compare_graphs, select_plans


def panels():
    ops = {"prefill.rms": 2, "decode.rms": 2}
    left = dict(task="forward-worker-comparison", graph_sha256="a"*64, weights_sha256="b"*64,
                hardware="gpu", host_sha256="c"*64, diagnostic_sha256="d"*64,
                workers_sha256=["e"*64, "f"*64], session_mib=1, widths=[2, 2],
                shared_requests=[dict(prefill=2, decode=2) for _ in range(2)],
                operator_widths=[ops, ops], trials=[
                    dict(prompt_lengths=[1, n], generated=4, output_sha256="9"*64,
                         orders=[[0, 1], [1, 0]]*2, binding_widths=[ops, ops],
                         burst_ms=[[10]*4, [8]*4]) for n in (2, 4)])
    right = deepcopy(left)
    right["workers_sha256"].reverse()
    for trial in right["trials"]:
        trial["burst_ms"].reverse()
    return left, right


class WorkerTest(unittest.TestCase):
    def test_fixed_and_mixed_workers(self):
        a, b = panels()
        c, d = panels()
        for report in (c, d):
            report.update(task="routed-worker-comparison", graph_sha256="7"*64,
                          route=dict(schema="decoder-shared-batch-v1", lengths=[1], batch_size=2,
                                     hardware=report.pop("hardware"), host_sha256=report.pop("host_sha256")))
            for trial in report["trials"]:
                lengths = trial.pop("prompt_lengths")
                trial.update(lengths=lengths, checks=[
                    dict(lengths=lengths, profiles=["candidate", "control"], generated=17,
                         output_sha256=trial["output_sha256"], hardware="gpu", host_sha256="c"*64,
                         mixed_projections=[dict(phase="decode", control=1, candidate=1, launches=2)])
                    for _ in range(2)])
        self.assertTrue(compare_executors(a, b, c, d)["repeated_improvement"])
        with self.assertRaises(ValueError):
            compare_executors(a, b, d, c)
        d["trials"][0]["burst_ms"][0] = [11]*4
        self.assertFalse(compare_executors(a, b, c, d)["repeated_improvement"])
        for key, value in (("output_sha256", "8"*64), ("profiles", ["control"]*2),
                           ("mixed_projections", []), ("hardware", "other")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                changed = deepcopy(d)
                changed["trials"][0]["checks"][1][key] = value
                compare_executors(a, b, c, changed)

    def test_reverse_and_paired_majority(self):
        a, b = panels()
        self.assertTrue(compare(a, b)["repeated_improvement"])
        b["trials"][1]["burst_ms"][0] = [4, 5, 11, 12]
        result = compare(a, b)
        self.assertFalse(result["repeated_improvement"])
        row = result["trials"][1]["measurements"][1]
        self.assertEqual(row, dict(speedup=1.25, wins=2, pairs=4))

    def test_reject_unmatched_measurements(self):
        a, b = panels()
        for key, value in (("graph_sha256", "8"*64), ("hardware", "other"), ("widths", [1, 2]),
                           ("workers_sha256", a["workers_sha256"]), ("session_mib", True),
                           ("task", "forward"), ("shared_requests", [])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(a, dict(b, **{key: value}))
        for key, value in (("generated", 2), ("output_sha256", "4"*64), ("binding_widths", []),
                           ("orders", [[False, True], [1, 0]]*2), ("burst_ms", [[1]*4, [0]*4])):
            changed = deepcopy(b)
            changed["trials"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(a, changed)


def decoder_pair():
    left = dict(task="decoder-worker-comparison", graph_sha256="a"*64, weights_sha256="b"*64,
                hardware="gpu", host_sha256="c"*64, sdk_sha256="d"*64, session_mib=4, token_start=0,
                files_sha256={"muxrt_model.json": "1"*64, "weights.bin": "b"*64},
                diagnostic=dict(ids=[0, 1], positions=17, width=48, logits_sha256="2"*64),
                workers_sha256=dict(baseline="e"*64, candidate="f"*64), reports={})
    right = deepcopy(left)
    right["workers_sha256"] = dict(baseline="f"*64, candidate="e"*64)
    for report in left, right:
        times = {"baseline": 10, "candidate": 8} if report is left else {"baseline": 8, "candidate": 10}
        for length in ("4", "16"):
            medians = {mode: dict(first_ms=5, next16_ms=t) for mode, t in times.items()}
            samples = [dict(pair=i, mode=mode, **medians[mode]) for i in range(24)
                       for mode in list(times)[::1 if i%2 == 0 else -1]]
            report["reports"][length] = dict(ids=list(range(17)), top8_sha256="3"*64,
                                             samples=samples, medians=medians)
    return left, right


class PrefillComparison(unittest.TestCase):
    def reports(self):
        first, reverse = decoder_pair()
        for panel, widths in ((first, [8, 16]), (reverse, [16, 8])):
            panel.pop("workers_sha256")
            panel.update(task="decoder-prefill-comparison", worker_sha256="e"*64, prefill_limit=16, widths=widths)
            panel["diagnostic"]["prompt_ids"] = list(range(16))
            panel["reports"]["4"]["blocks"] = [[4], [4]]
            panel["reports"]["16"]["blocks"] = [[8, 8] if n == 8 else [16] for n in widths]
        return first, reverse

    def test_request_only_schedule(self):
        result = compare(*self.reports())
        self.assertEqual(result["blocks"]["16"], [[8, 8], [16]])
        self.assertTrue(result["repeated_improvement"]["decode"])

    def test_reject_unrelated_diagnostic(self):
        pair = self.reports()
        for panel in pair:
            panel["diagnostic"]["ids"] = [1, 0]
        with self.assertRaisesRegex(ValueError, "diagnostic IDs"):
            compare(*pair)

    def test_bind_prefill_to_external_and_activity_reports(self):
        comparison = compare(*self.reports())
        comparison["hardware"] = "gpu, driver, capability"
        reports, traces = [], []
        for i, width in enumerate(comparison["widths"]):
            def run(engine):
                return dict(engine=engine, runtime=None, peak_mib=15,
                            samples=[dict(case=0, length=16, ids=[1, 2], first_ms=2, remaining_ms=4)])
            identity = dict(weights_sha256="b"*64, worker_sha256="e"*64, graph_sha256=str(i)*64,
                            checkpoint_sha256="a"*64, config_sha256="f"*64, session_mib=4, prefill_rows=width,
                            graph_without_prefill_rows_sha256="9"*64)
            reports.append(dict(identity=identity, hardware="gpu, driver", host_sha256="c"*64, sdk_sha256="d"*64,
                                seed=1, capacity=32, generated=2, prompts_sha256="0"*64, nvml_poll_ms=10,
                                runs=[run(name) for name in ("muxrt", "vllm", "vllm", "muxrt")]))
            blocks = comparison["blocks"]["16"][i]
            timing = dict(span_us=5, kernel_us={"projection": 2}, launches={"projection": 1},
                          specializations={}, inter_step_gap_us=0)
            traces.append(dict(hardware=comparison["hardware"], host_sha256="c"*64, worker_sha256="e"*64,
                               weights_sha256="b"*64, graph_sha256=str(i)*64, plan_sha256=("0a"[i])*64,
                               prompt_tokens=16, prompt_blocks=blocks, decode_steps=1, measured_requests=1,
                               generated=[1, 2], prefill=dict(steps=len(blocks), mean_request=timing),
                               decode=dict(steps=1, mean_request=timing),
                               verified_projections=[dict(phase=phase, kernel="projection", launches_per_request=1,
                                                         kernel_us_per_request=2) for phase in ("prefill", "decode")]))
        result = bind_prefill(comparison, *reports, *traces)
        self.assertEqual(result["profiles"][0]["prefill"]["projection_us"], 2)
        for field, value in (("plan_sha256", "1"*64), ("prompt_blocks", [8, 8]), ("generated", [2, 1])):
            with self.assertRaises(ValueError):
                bind_prefill(comparison, *reports, traces[0], dict(traces[1], **{field: value}))
        with self.assertRaises(ValueError):
            bind_prefill(comparison, *reports[::-1], *traces)

    def test_reject_changed_schedule_or_worker(self):
        for key, value in (("worker_sha256", "9"*64), ("widths", [8, 16]), ("prefill_limit", 8)):
            first, reverse = self.reports()
            with self.assertRaises(ValueError):
                compare(first, dict(reverse, **{key: value}))
        first, reverse = self.reports()
        reverse["reports"]["16"]["blocks"][1] = [16]
        with self.assertRaisesRegex(ValueError, "block trace"):
            compare(first, reverse)


class DecoderWorkerTest(unittest.TestCase):
    def test_switch_probe_keeps_raw_gate_and_normalizes_worker_order(self):
        first, reverse = decoder_pair()
        original = compare(first, reverse)
        for report in (first, reverse):
            for panel in report["reports"].values():
                previous = "baseline"
                panel["switch_probe"] = deepcopy(panel["samples"])
                for sample in panel["switch_probe"]:
                    sample["previous"] = previous
                    sample["repeat"] = dict(first_ms=5, next16_ms=sample["next16_ms"])
                    sample["first_ms"] += 3 if previous != sample["mode"] else 1
                    previous = sample["mode"]
        actual = compare(first, reverse)
        probes = actual.pop("switch_probe")
        self.assertEqual(actual, original)
        for order in ("forward", "reverse"):
            row = probes[order]["16"]
            self.assertEqual(row["prefill"]["excess_ms"], 2)
            self.assertEqual(row["decode"]["repeat_speedup"], 1.25)
            self.assertEqual(row["decode"]["repeat_wins"], 24)

        control = dict(first, task="decoder-switch-control", worker_sha256="e"*64,
                       manifest_sha256="1"*64, reports={})
        for length, panel in first["reports"].items():
            same = deepcopy(panel["switch_probe"])
            for sample in same:
                sample["first_ms"] = 5
            control["reports"][length] = dict(ids=panel["ids"], single=same, dual=panel["switch_probe"])
        result = bind_switch_control(first, control)
        self.assertEqual(result["lengths"]["16"]["prefill"]["difference_ms"], 2)
        for field in ("worker_sha256", "manifest_sha256", "hardware"):
            with self.assertRaisesRegex(ValueError, "unmatched switch control"):
                bind_switch_control(first, dict(control, **{field: "0"*64}))
        for bad in (dict(previous="candidate"), dict(pair=True), dict(mode="candidate"),
                    dict(repeat={}), dict(first_ms=float("nan")), dict(next16_ms=-1)):
            changed = deepcopy(reverse)
            changed["reports"]["4"]["switch_probe"][0].update(bad)
            with self.assertRaisesRegex(ValueError, "switch probe"):
                compare(first, changed)
        del reverse["reports"]["4"]["switch_probe"]
        with self.assertRaisesRegex(ValueError, "incomplete switch probe"):
            compare(first, reverse)

    def test_slot_bias_cannot_promote_a_worker(self):
        first, reverse = decoder_pair()
        for report in (first, reverse):
            for panel in report["reports"].values():
                for i, sample in enumerate(panel["samples"]):
                    sample["next16_ms"] += 4*(i % 2)
                for times in panel["medians"].values():
                    times["next16_ms"] += 2
        result = compare(first, reverse)
        self.assertFalse(result["repeated_improvement"]["decode"])
        for order in ("forward", "reverse"):
            row = result["order_effects"][order]["16"]["decode"]
            self.assertEqual(row["first_wins"], 24)
            self.assertEqual(row["second_over_first"], 13/9)
            self.assertEqual(row["block_wins"], 12)
            self.assertEqual(row["block_speedup"], 12/10)
            self.assertEqual(result[order]["16"]["decode"]["wins"], 12)

    def test_two_graphs_require_matched_outputs_and_repeated_gain(self):
        first = decoder_pair()
        peer = decoder_pair()
        with self.assertRaisesRegex(ValueError, "distinct"):
            compare_graphs(*first, *peer)
        for report in peer:
            report["graph_sha256"] = "8"*64
            report["files_sha256"]["muxrt_model.json"] = "9"*64
        self.assertTrue(compare_graphs(*first, *peer)["repeated_improvement"]["decode"])
        row = peer[0]["reports"]["4"]
        row["medians"]["candidate"]["next16_ms"] = 12
        for sample in row["samples"]:
            if sample["mode"] == "candidate":
                sample["next16_ms"] = 12
        self.assertFalse(compare_graphs(*first, *peer)["repeated_improvement"]["decode"])
        for report in peer:
            report["reports"]["4"]["top8_sha256"] = "a"*64
        with self.assertRaisesRegex(ValueError, "different graph outputs"):
            compare_graphs(*first, *peer)
        for report in peer:
            report["sdk_sha256"] = "a"*64
        with self.assertRaisesRegex(ValueError, "sdk_sha256"):
            compare_graphs(*first, *peer)

    def test_reverse_requires_same_cyclic_prompts(self):
        left, right = decoder_pair()
        for panel in left, right:
            panel.update(token_start=40, token_period=8, capacity=32)
        self.assertEqual(compare(left, right)["token_period"], 8)
        with self.assertRaisesRegex(ValueError, "changed cyclic"):
            compare(left, dict(right, token_period=4))

    def test_worker_profiles_bind_to_physical_plan(self):
        result = compare(*decoder_pair())
        def probe(worker, name, us):
            symbol = name+"<4>"
            timing = dict(span_us=16, inter_step_gap_us=2, kernel_us={name: us, "compute": 2},
                          specializations={symbol: dict(launches=1, kernel_us=us)})
            rows = [dict(phase=phase, rows=1, inputs=576, outputs=192, launches_per_request=1,
                         kernel=symbol, nodes=[2], kernel_us_per_request=us) for phase in ("prefill", "decode")]
            return dict(hardware="gpu", host_sha256="c"*64, worker_sha256=worker*64, weights_sha256="b"*64,
                        plan_sha256="a"*64, graph_sha256="8"*64, measured_requests=4, generated=[1, 2],
                        prompt_tokens=16, decode_steps=1, verified_projections=rows,
                        prefill=dict(mean_request=timing), decode=dict(mean_request=timing))
        a, b = probe("e", "tiled_projection", 10), probe("f", "narrow_projection", 8)
        activity = bind_activity(result, a, b)
        self.assertEqual(len(activity["changes"]), 2)
        self.assertEqual(activity["workers"][1]["decode"], dict(
            span_us=16, projection_us=8, other_kernel_us=2, inter_step_gap_us=2, within_step_gap_us=4))
        with self.assertRaisesRegex(ValueError, "worker_sha256"):
            bind_activity(result, b, a)
        for key in ("graph_sha256", "plan_sha256", "weights_sha256"):
            with self.assertRaisesRegex(ValueError, key):
                bind_activity(result, a, dict(b, **{key: "9"*64}))
        with self.assertRaisesRegex(ValueError, "unmeasured"):
            bind_activity(result, dict(a, prompt_tokens=9), dict(b, prompt_tokens=9))
        b["decode"]["mean_request"]["span_us"] = 11
        with self.assertRaisesRegex(ValueError, "timing"):
            bind_activity(result, a, b)
        b["verified_projections"][0]["kernel"] = "narrow_projection<12>"
        with self.assertRaisesRegex(ValueError, "specialization"):
            bind_activity(result, a, b)

    def test_reversed_metrics_and_ties(self):
        result = compare(*decoder_pair())
        self.assertEqual(result["repeated_improvement"], dict(prefill=False, decode=True))
        for order in ("forward", "reverse"):
            self.assertEqual(result[order]["16"]["decode"], dict(speedup=1.25, wins=24, pairs=24))
            self.assertEqual(result[order]["16"]["prefill"]["wins"], 0)

    def test_reject_changed_evidence(self):
        for key in ("sdk_sha256", "session_mib", "token_start", "files_sha256", "workers_sha256",
                    "top8_sha256", "ids", "medians", "samples"):
            left, right = decoder_pair()
            panel = right["reports"]["4"]
            if key == "medians":
                panel[key]["baseline"]["first_ms"] = 4
            elif key == "samples":
                panel[key].reverse()
            elif key == "ids":
                panel[key][0] = 7
            elif key == "top8_sha256":
                panel[key] = "4"*64
            else:
                right[key] = left["workers_sha256"] if key == "workers_sha256" else None
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(left, right)


class PlanComparison(unittest.TestCase):
    def plans(self):
        left, right = decoder_pair()
        for panel in (left, right):
            panel.update(task="decoder-plan-comparison", logical_sha256="7"*64, batch_size=1,
                         files_sha256={"worker": "e"*64, "weights.bin": "b"*64},
                         workers_sha256=dict(baseline="e"*64, candidate="e"*64))
            order = [0, 1] if panel is left else [1, 0]
            panel["plans_sha256"] = [str(i)*64 for i in order]
            panel["physical_nodes"] = [dict(prefill=5-i, decode=4-i) for i in order]
            panel["session_mib"] = [7-i for i in order]
        return left, right

    def workloads(self):
        screen = self.plans()
        holdout = self.plans()
        for panel in holdout:
            panel["reports"] = {"5": panel["reports"]["4"], "17": panel["reports"]["16"]}
            panel["token_start"] = 20
        for panel in (*screen, *holdout):
            for trial in panel["reports"].values():
                for row in [*trial["samples"], *trial["medians"].values()]:
                    row["first_ms"] = row["next16_ms"]/2
            start = panel["token_start"]
            panel["diagnostic"]["prompt_ids"] = list(range(start, start+16))
        return (*screen, *holdout)

    def test_select_plan_in_both_orders(self):
        panels = self.workloads()
        policy = select_plans(*panels, 6)
        self.assertEqual(policy["selected"], "candidate")
        self.assertEqual(policy["graph_sha256"], panels[0]["plans_sha256"][1])
        self.assertEqual(policy["failed_measurements"], [])
        with self.assertRaisesRegex(ValueError, "budget"):
            select_plans(*panels, 5)
        for panel in panels:
            panel["session_mib"] = panel["session_mib"][::-1]
        self.assertEqual(select_plans(*panels, 6)["selected"], "control")

    def test_slow_reverse_holdout_blocks_promotion(self):
        panels = self.workloads()
        sample = panels[3]["reports"]["5"]
        sample["medians"]["baseline"]["first_ms"] = 7
        for row in sample["samples"]:
            if row["mode"] == "baseline":
                row["first_ms"] = 7
        policy = select_plans(*panels, 7)
        self.assertEqual(policy["selected"], "control")
        self.assertEqual(policy["failed_measurements"],
                         [dict(panel="holdout", order="reverse", length=5, phase="prefill")])

    def test_block_regression_overrides_paired_majority(self):
        panels = self.workloads()
        trial = panels[0]["reports"]["4"]
        for sample in trial["samples"]:
            if sample["pair"] in range(0, 14, 2) and sample["mode"] == "candidate":
                sample["next16_ms"] = 15
        policy = select_plans(*panels, 7)
        self.assertEqual(policy["screen"]["forward"]["4"]["decode"]["wins"], 17)
        self.assertEqual(policy["selected"], "control")
        self.assertEqual(policy["failed_measurements"],
                         [dict(panel="screen", order="forward", length=4, phase="decode")])

    def test_reject_diagnostic_and_timed_id_disagreement(self):
        panels = self.workloads()
        for panel in panels[:2]:
            panel["diagnostic"]["ids"] = [2, 3]
        with self.assertRaisesRegex(ValueError, "diagnostic IDs"):
            select_plans(*panels, 7)

    def test_holdout_must_bind_independent_prompts(self):
        for key, value, message in (("token_start", 15, "overlapping prompt"),
                                    ("sdk_sha256", "8"*64, "sdk_sha256"),
                                    ("prompt_ids", list(range(16)), "diagnostic prompt"),
                                    ("prompt_ids", None, "missing diagnostic")):
            panels = self.workloads()
            for report in panels[2:]:
                target = report["diagnostic"] if key == "prompt_ids" else report
                target[key] = value
            with self.assertRaisesRegex(ValueError, message):
                select_plans(*panels, 7)
        with self.assertRaisesRegex(ValueError, "overlapping validation"):
            select_plans(*self.plans(), *self.plans(), 7)

    def test_activity_bound_to_ordered_plans(self):
        result = compare(*self.plans())
        probes = [dict(hardware="gpu", host_sha256="c"*64, worker_sha256="e"*64, weights_sha256="b"*64,
                       plan_sha256=plan, graph_sha256="8"*64, measured_requests=4, generated=[1, 2],
                       prompt_tokens=8, decode_steps=1, prefill=dict(mean_request={}), decode=dict(mean_request={}))
                  for plan in result["plans_sha256"]]
        self.assertEqual(bind_activity(result, *probes)["generated"], [1, 2])
        with self.assertRaisesRegex(ValueError, "plan_sha256"):
            bind_activity(result, *reversed(probes))
        for key, value in (("generated", [1, 3]), ("host_sha256", "d"*64), ("prompt_tokens", 12),
                           ("worker_sha256", "4"*64), ("weights_sha256", "9"*64), ("hardware", "other")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                bind_activity(result, probes[0], dict(probes[1], **{key: value}))

    def test_reverse_plan_identity_and_memory(self):
        left, right = self.plans()
        result = compare(left, right)
        self.assertTrue(result["repeated_improvement"]["decode"])
        self.assertFalse(result["repeated_improvement"]["prefill"])
        for key in ("plans_sha256", "session_mib", "physical_nodes"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(left, dict(right, **{key: left[key]}))
