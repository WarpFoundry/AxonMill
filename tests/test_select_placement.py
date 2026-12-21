from copy import deepcopy
import unittest

from axonmill.compilers.select_placement import MODES, screen
from axonmill.compilers.graph_profile import decode_gaps
from axonmill.compilers.compare_stream_workers import paired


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
