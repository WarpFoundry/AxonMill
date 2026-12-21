from copy import deepcopy
import unittest

from axonmill.compilers.select_placement import MODES, screen
from axonmill.compilers.graph_profile import decode_gaps
from axonmill.compilers.stream_screen import screen as screen_workers
from axonmill.compilers.compare_stream_workers import control_costs, paired


class PlacementTest(unittest.TestCase):
    def setUp(self):
        runs = []
        for mode in MODES+MODES[::-1]:
            n = {"compact": 1, "pair": 2, "inherit": 3}[mode]
            settings = dict(cpu_placement=mode, launcher=[0, 1, 2], active=list(range(n)))
            samples = [dict(case=i, length=(16, 128, 512)[i%3], ids=[i]*16, first_ms=2, remaining_ms=n+1)
                       for i in range(6, 30)]
            runs.append(dict(engine="muxrt", runtime=settings, peak_mib=4, samples=samples))
        h = "a"*64
        self.report = dict(host_sha256=h, sdk_sha256=h, hardware="gpu", tokenizer_sha256=h, prompts_sha256=h,
                           generated=16, capacity=528, seed=2901, nvml_poll_ms=10, runs=runs,
                           identity=dict(manifest_sha256=h, worker_sha256=h, graph_sha256=h,
                                         checkpoint_sha256=h, weights_sha256=h))

    def test_selection_and_regression(self):
        self.assertEqual(screen(self.report)["placement"], "compact")
        self.report["runs"][3]["samples"][0]["remaining_ms"] = 10
        self.assertEqual(screen(self.report)["placement"], "pair")
        self.report["runs"][1]["peak_mib"] = 6
        self.assertEqual(screen(self.report)["placement"], "inherit")

    def test_reject_mismatched_replays(self):
        for key in ("mask", "order", "token", "time"):
            report = deepcopy(self.report)
            run = report["runs"][2]
            if key == "mask":
                run["runtime"]["active"] = [4]
            elif key == "order":
                report["runs"].reverse()
                report["runs"].pop()
            elif key == "token":
                run["samples"][4]["ids"][1] = 6
            else:
                run["samples"][0]["first_ms"] = float("nan")
            with self.assertRaises(ValueError):
                screen(report)

    def test_fixed_worker_comparison(self):
        report = self.report
        control = report["control"] = dict(report["identity"], worker_sha256="b"*64)
        names = [control, report["identity"], report["identity"], control]
        report["runs"] = [dict(deepcopy(report["runs"][0]), worker_sha256=item["worker_sha256"])
                          for item in names]
        for i, row in enumerate(report["runs"]):
            row["runtime"]["stream_turns"] = 16
            for sample in row["samples"]:
                sample["remaining_ms"] = 2 if i in (1, 2) else 4
        self.assertEqual(paired(report, deepcopy(report))[0]["minimum_speedup"]["decode"], 2)
        swapped = deepcopy(report)
        swapped["control"], swapped["identity"] = swapped["identity"], swapped["control"]
        swapped["runs"] = [swapped["runs"][i] for i in (1, 0, 3, 2)]
        self.assertEqual(paired(report, swapped, reverse_second=True), paired(report, report))
        with self.assertRaises(ValueError):
            paired(report, swapped)
        with self.assertRaises(ValueError):
            paired(report, report, reverse_second=True)
        swapped["runs"][0]["worker_sha256"] = control["worker_sha256"]
        with self.assertRaisesRegex(ValueError, "reversed worker runs"):
            paired(report, swapped, reverse_second=True)
        bound = deepcopy(report)
        bound["device_sha256"] = "c"*64
        for key in ("identity", "control"):
            bound[key]["plan_sha256"] = "d"*64
        self.assertEqual(paired(bound, deepcopy(bound))[0]["plan_sha256"], "d"*64)
        for other in (report, dict(bound, device_sha256="e"*64)):
            with self.assertRaisesRegex(ValueError, "different comparison"):
                paired(bound, other)
        for partial in (dict(report, device_sha256="c"*64), dict(bound, device_sha256=None)):
            with self.assertRaisesRegex(ValueError, "digest"):
                paired(partial, partial)
        for field in ("worker", "deployment", "turns", "outputs", "cases"):
            bad = deepcopy(report)
            run = bad["runs"][1]
            if field == "worker":
                run["worker_sha256"] = "b"*64
            elif field == "deployment":
                bad["control"]["weights_sha256"] = "e"*64
            elif field == "turns":
                run["runtime"]["stream_turns"] = 1
            elif field == "outputs":
                run["samples"][0]["ids"][3] += 1
            else:
                run["samples"].pop()
            with self.subTest(field=field), self.assertRaises(ValueError):
                paired(report, bad)

    def test_worker_screen_preserves_each_workload_and_order(self):
        def pair(key):
            report = deepcopy(self.report)
            report["device_sha256"] = "c"*64
            report["identity"].update(checkpoint_sha256=key*64, weights_sha256=key*64,
                                      direct_stream=dict(cpu_placement="inherit", turns=1), plan_sha256="d"*64)
            report["control"] = dict(report["identity"], worker_sha256="b"*64)
            report["runs"] = [dict(deepcopy(report["runs"][0]), worker_sha256=w*64) for w in "baab"]
            reverse = deepcopy(report)
            reverse["identity"], reverse["control"] = reverse["control"], reverse["identity"]
            reverse["runs"] = [reverse["runs"][i] for i in (1, 0, 3, 2)]
            return report, reverse

        first, second = pair("e"), pair("f")
        self.assertTrue(screen_workers([first, second])["no_regression"])
        for bad in ([first], [first, first], [first, second[::-1]]):
            with self.assertRaises(ValueError):
                screen_workers(bad)
        trial = second[1]["runs"][0]
        trial["peak_mib"] += 1
        for row in trial["samples"]:
            if row["length"] == 512:
                row["remaining_ms"] *= 2
        result = screen_workers([first, second])
        self.assertFalse(result["no_regression"])
        case = result["checkpoints"]["f"*64]
        self.assertEqual(case["regressions"], ["peak_mib", "decode@512"])
        self.assertEqual(case["lengths"]["512"]["decode"]["speedup"], 1)
        self.assertEqual(case["lengths"]["512"]["decode"]["minimum_order_speedup"], .5)

    def test_profile_costs_use_only_the_control_worker(self):
        base = dict(self.report["identity"], plan_sha256="d"*64,
                    direct_stream=dict(turns=1, cpu_placement=MODES[0]))
        report = dict(self.report, control=base)
        timing = dict(span_us=10, inter_step_gap_us=1, copy_bytes=0,
                      kernel_us=dict(projection=6, other=2), launches=dict(projection=2))
        phases = ("prefill", "decode")
        bindings = [dict(kernel="projection", phase=p, launches_per_request=2,
                         kernel_us_per_request=6) for p in phases]
        profiles = [dict(base, prompt_tokens=n, hardware="gpu", host_sha256="a"*64,
                         decode_steps=15, verified_projections=bindings,
                         **{p: dict(mean_request=timing) for p in phases}) for n in (16, 128, 512)]
        costs = control_costs(report, profiles)
        self.assertEqual(costs[512]["decode"]["gap_only_speedup_limit"], 1.25)
        self.assertEqual(costs[16]["prefill"]["projection_fraction"], .6)
        for key, value in (("worker_sha256", "b"*64), ("plan_sha256", "c"*64),
                           ("direct_stream", {}), ("prompt_tokens", 128), ("decode_steps", 16),
                           ("verified_projections", [])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                control_costs(report, [dict(profiles[0], **{key: value}), *profiles[1:]])
        with self.assertRaises(ValueError):
            control_costs(report, profiles[:-1])

    def test_gaps(self):
        markers, events = [], []
        for step in range(6):
            start = step*1000
            markers.append(f"{start} parsed")
            if step%3:
                markers.append(f"{start+50} submit")
                events.append((start+100, start+200, "feedback", ""))
            events.append((start+300, start+500, "argmax_token", ""))
            markers.extend([f"{start+350} copy", f"{start+600} ready", f"{start+700} reply"])
        result = decode_gaps(markers, events, 1, 1, 2)
        self.assertEqual(result["round_trip"]["count"], 1)
        self.assertEqual(result["round_trip"]["total_us"], 0.3)
        self.assertAlmostEqual(sum(x["total_us"] for x in result.values()), 0.6)
        for bad in (markers[1:], markers+["7000 extra"], [*markers[:-2], "5400 ready", markers[-1]]):
            with self.assertRaises(ValueError):
                decode_gaps(bad, events, 1, 1, 2)
