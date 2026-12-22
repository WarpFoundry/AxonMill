from copy import deepcopy
from unittest import TestCase

from axonmill.compilers.prefix import graph_digest
from axonmill.compilers.select_regions import decode_first, select


def fixture():
    def package(n):
        return dict(manifest_sha256=str(n)*64, worker_sha256="1"*64, weights_sha256="2"*64,
                    session_mib=3, library_sha256="3"*64 if n else None)
    artifacts = dict(original=package(0), fast=package(1), slow=package(2))
    cases = dict(screen=[c*64 for c in "abc"], holdout=[c*64 for c in "def"])
    runs = []
    for panel, ids in cases.items():
        for order in (artifacts, reversed(artifacts)):
            for name in order:
                ns = {"original": 100, "fast": 90, "slow": 99}[name]
                runs.append(dict(panel=panel, name=name, peak_bytes=50, warmup_ns=150000000,
                                 warmup_rounds=3, outputs=ids.copy(), latency_ns=[[ns]*7 for _ in ids]))
    return dict(schema="static-replay-v1", artifacts=artifacts, runs=runs, cases=cases, repeats=7,
                hardware="test", host_sha256="8"*64, device_sha256="9"*64)


class RegionTests(TestCase):
    def test_native_control_pins_library(self):
        report = fixture()
        report["artifacts"]["original"]["library_sha256"] = "3"*64
        self.assertEqual(select(report, 3)["selected"], "fast")
        report["artifacts"]["fast"]["library_sha256"] = "4"*64
        with self.assertRaisesRegex(ValueError, "changed library"):
            select(report, 3)

    def test_appended_library_pins_the_entire_prefix(self):
        report = fixture()
        for name, item in report["artifacts"].items():
            item.update(library_sha256="3"*64, extra_library_sha256=["4"*64])
        fast = report["artifacts"]["fast"]
        fast["extra_library_sha256"].append("5"*64)
        self.assertEqual(select(report, 3)["selected"], "fast")
        for extras in (["5"*64], ["4"*64, "4"*64], ["4"*64, "5"*64, "6"*64]):
            fast["extra_library_sha256"] = extras
            with self.subTest(extras=extras), self.assertRaises(ValueError):
                select(report, 3)

    def test_select_and_holdout(self):
        report = fixture()
        self.assertEqual(select(report, 3)["selected"], "fast")
        report["runs"][-2]["latency_ns"][2] = [98]*7
        policy = select(report, 3)
        self.assertEqual((policy["screened"], policy["selected"]), ("fast", "original"))
        with self.assertRaisesRegex(ValueError, "ineligible"):
            select(report, 3, lambda rows: "slow")

    def test_multiple_runs(self):
        r = fixture()
        second = deepcopy(r)
        second["runs"][1]["peak_bytes"] += 1
        self.assertEqual(select(r, 3, repeats=[second])["selected"], "original")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            select(r, 3, repeats=[r])
        with self.assertRaisesRegex(ValueError, "incomparable"):
            select(r, 3, repeats=[dict(second, device_sha256="c"*64)])

    def test_reject_invalid_panels(self):
        for path, value in [(("runs", 4, "name"), "original"), (("runs", 0, "outputs", 0), "8"*64),
                            (("runs", 0, "latency_ns", 1, 0), True), (("runs", 3, "warmup_ns"), 20),
                            (("cases", "holdout", 2), "a"*64), (("artifacts", "fast", "weights_sha256"), "e"*64)]:
            r = fixture()
            item = r
            for key in path[:-1]:
                item = item[key]
            item[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                select(r, 3)

    def test_reject_failed_candidates(self):
        for change in (dict(peak_bytes=51), dict(outputs=["0"*64]*3)):
            report = fixture()
            report["runs"][4].update(change)
            self.assertEqual(select(report, 3)["selected"], "original")
        report = fixture()
        report["artifacts"]["fast"]["session_mib"] = 4
        self.assertEqual(select(report, 4)["selected"], "original")
        with self.assertRaises(ValueError):
            select(report, 1)


def decoder():
    report = fixture()
    report.update(schema="decoder-replay-v1", generated=17, prompt_lengths=[3, 8, 16])
    for item in report["artifacts"].values():
        del item["library_sha256"]
        item["graph_sha256"] = item["manifest_sha256"]
    for row in report["runs"]:
        row["first_ns"] = row.pop("latency_ns")
        row["next16_ns"] = [[100]*7 for _ in range(3)]
    return report


def scored():
    report = decoder()
    report.update(schema="decoder-replay-v2", vocabulary=9)
    report["top_scores"] = {name: {panel: [[[[i, 10.-i] for i in range(8)] for _ in range(17)]
                                            for _ in cases] for panel, cases in report["cases"].items()}
                            for name in report["artifacts"]}
    for row in report["runs"]:
        row["outputs"] = [graph_digest([0]*17)]*3
    return report


class DecoderRegions(TestCase):
    def test_release_budget_is_bound_to_timing_scores_and_repeats(self):
        report = scored()
        report["generated"] = 16
        for row in report["runs"]:
            row["next15_ns"] = row.pop("next16_ns")
            row["outputs"] = [graph_digest([0]*16)]*3
        with self.assertRaisesRegex(ValueError, "incomplete score trajectory"):
            select(report, 3)
        for panels in report["top_scores"].values():
            for cases in panels.values():
                for steps in cases:
                    steps.pop()
        self.assertEqual(select(report, 3)["selected"], "fast")
        with self.assertRaisesRegex(ValueError, "incomparable"):
            select(report, 3, repeats=[scored()])
        report["runs"][1]["next15_ns"][-1] = [110]*7
        self.assertNotEqual(select(report, 3)["selected"], "fast")

    def test_protected_decoder_rechecks_each_order_length_and_import(self):
        report = scored()
        protected = report["artifacts"]["slow"]["graph_sha256"]
        repeat = deepcopy(report)
        repeat["runs"][0]["warmup_ns"] += 1

        def replay():
            return select(report, 3, repeats=[repeat], min_speedup=1, protect_graph=protected)

        policy = replay()
        self.assertEqual(policy["protected_graph_sha256"], protected)
        self.assertEqual(policy["selected"], "fast")
        # A small regression on only the second capture passes the seed.
        for panel in ("holdout", "screen"):
            trial = [r for r in repeat["runs"] if r["panel"] == panel and r["name"] == "fast"][-1]
            trial["first_ns"][1] = [100]*7
            policy = replay()
            self.assertEqual(policy["screened"], "fast" if panel == "holdout" else "slow")
            self.assertEqual(policy["selected"], "slow")
            self.assertIn("protected_first@8", policy["scores"][panel]["fast"]["failures"])
            trial["first_ns"][1] = [90]*7
        for table in (report, repeat):
            table["artifacts"]["slow"]["session_mib"] = 2
            for row in table["runs"]:
                if row["name"] == "slow":
                    row["next16_ns"][0] = [99]*7
                    row["peak_bytes"] = 49
        self.assertEqual(replay()["scores"]["screen"]["fast"]["failures"],
                         ["protected_decode@3", "protected_peak", "protected_reservation"])
        repeat["top_scores"]["slow"]["holdout"][0][0][-1][-1] -= .01
        with self.assertRaisesRegex(ValueError, "failed seed"):
            replay()

    def test_protection_requires_ranked_reports_and_measured_graph(self):
        report = scored()
        repeat = deepcopy(report)
        repeat["runs"][0]["warmup_ns"] += 1
        with self.assertRaisesRegex(ValueError, "repeated ranked"):
            select(report, 3, protect_graph="a"*64)
        with self.assertRaisesRegex(ValueError, "one measured"):
            select(report, 3, repeats=[repeat], protect_graph="f"*64)

    def test_decode_priority_preserves_phase_and_holdout_checks(self):
        report = decoder()
        for row in report["runs"]:
            if row["name"] == "slow":
                row["next16_ns"] = [[95]*7 for _ in range(3)]
        self.assertEqual(select(report, 3)["selected"], "fast")
        policy = select(report, 3, decode_first)
        self.assertEqual((policy["ranking"], policy["selected"]), ("decode-first", "slow"))
        trial = next(row for row in report["runs"] if row["name"] == "slow" and row["panel"] == "holdout")
        trial["first_ns"][0] = [101]*7
        self.assertEqual(select(report, 3, decode_first)["selected"], "original")
        trial["first_ns"][0] = [99]*7
        trial["peak_bytes"] += 1
        self.assertEqual(select(report, 3, decode_first)["selected"], "original")
        with self.assertRaisesRegex(ValueError, "single-stream"):
            select(fixture(), 3, decode_first)

    def test_first_token_panel_filters_fast_plan_and_binds_repeats(self):
        report = scored()
        report.update(schema="decoder-replay-v3", check_cases=["1"*64, "2"*64],
                      first_tokens={k: [3, 5] for k in report["artifacts"]})
        policy = select(report, 3)
        self.assertEqual(policy["selected"], "fast")
        self.assertEqual(policy["check_cases_sha256"], graph_digest(report["check_cases"]))
        other = deepcopy(report)
        other["runs"][0]["warmup_ns"] += 1
        other["first_tokens"]["fast"][1] = 7
        result = select(report, 3, repeats=[other])
        self.assertEqual(result["selected"], "original")
        self.assertIn("first_tokens", result["scores"]["screen"]["fast"]["failures"])
        other["first_tokens"]["original"][0] = 2
        with self.assertRaisesRegex(ValueError, "different first-token control"):
            select(report, 3, repeats=[other])
        for key, invalid in (("check_cases", ["a"*64, "2"*64]),
                             ("check_cases", ["2"*64]*2), ("check_cases", []),
                             ("schema", "decoder-replay-v2"), ("first_tokens", {})):
            with self.assertRaisesRegex(ValueError, "first-token"):
                select(dict(report, **{key: invalid}), 3)
        for invalid in ([True, 1], [-1, 2], [2, 9], [5]):
            bad = deepcopy(report)
            bad["first_tokens"]["slow"] = invalid
            with self.assertRaisesRegex(ValueError, "first-token"):
                select(bad, 3)

    def test_check_tail_mismatch_vetoes_fast_plan_even_on_one_import(self):
        report = scored()
        checks = [dict(prompt="1"*64, steps=3), dict(prompt="2"*64, steps=1)]
        report.update(schema="decoder-replay-v4", check_cases=checks,
                      check_tokens={k: [[3, 4, 5], [2]] for k in report["artifacts"]})
        policy = select(report, 3)
        self.assertEqual(policy["selected"], "fast")
        self.assertEqual(policy["check_cases_sha256"], graph_digest(checks))
        repeat = deepcopy(report)
        repeat["runs"][0]["warmup_ns"] += 1
        repeat["check_tokens"]["fast"][0][-1] = 6
        policy = select(report, 3, repeats=[repeat])
        self.assertEqual(policy["selected"], "original")
        self.assertIn("check_tokens", policy["scores"]["screen"]["fast"]["failures"])
        repeat["check_tokens"]["original"][0][-1] = 6
        with self.assertRaisesRegex(ValueError, "continuation control"):
            select(report, 3, repeats=[repeat])
        for invalid in [[3], [3, 4, True], [3, 4, 9], [3, 4, -1], 3]:
            bad = deepcopy(report)
            bad["check_tokens"]["fast"][0] = invalid
            with self.assertRaises(ValueError):
                select(bad, 3)
        for invalid in [True, 0, 1, 2, 3.0]:
            bad = deepcopy(report)
            bad["check_cases"][0]["steps"] = invalid
            with self.assertRaises(ValueError):
                select(bad, 3)
        for key, value in [("first_tokens", {}), ("schema", "decoder-replay-v3")]:
            with self.assertRaises(ValueError):
                select(dict(report, **{key: value}), 3)
        for overlap in ["2"*64, "a"*64]:
            bad = deepcopy(report)
            bad["check_cases"][0]["prompt"] = overlap
            with self.assertRaises(ValueError):
                select(bad, 3)

    def test_changed_runner_up_with_identical_greedy_tokens(self):
        report = scored()
        policy = select(report, 3)
        self.assertTrue(policy["require_top_scores"])
        self.assertEqual(policy["selected"], "fast")
        for panel, step, reason in (("screen", 0, "prefill_scores"), ("holdout", 16, "decode_scores")):
            changed = deepcopy(report)
            changed["top_scores"]["fast"][panel][1][step][1][1] = 9.5
            policy = select(changed, 3)
            self.assertEqual(policy["selected"], "original")
            self.assertIn(reason, policy["scores"][panel]["fast"]["failures"])

    def test_incomplete_or_uncorrelated_scores(self):
        for entry in ([1, 9.], [8, float("inf")], [False, 9.], [8, 11.], [9, 10.], [8, 10.]):
            report = scored()
            report["top_scores"]["fast"]["screen"][0][0][0] = entry
            with self.assertRaisesRegex(ValueError, "score"):
                select(report, 3)
        report = scored()
        report["top_scores"]["fast"]["holdout"][0].pop()
        with self.assertRaisesRegex(ValueError, "score"):
            select(report, 3)
        report = scored()
        del report["top_scores"]
        with self.assertRaisesRegex(ValueError, "score"):
            select(report, 3)
        other = scored()
        other["top_scores"]["original"]["screen"][0][1][1][1] = 9.5
        with self.assertRaisesRegex(ValueError, "control scores"):
            select(scored(), 3, repeats=[other])

    def test_parity_prefers_smaller_reservation_without_relaxing_checks(self):
        report = decoder()
        report["artifacts"]["fast"]["session_mib"] = 2
        for row in report["runs"]:
            if row["name"] != "original":
                row["first_ns"] = [[100]*7 for _ in range(3)]
        self.assertEqual(select(report, 3)["selected"], "original")
        policy = select(report, 3, min_speedup=1)
        self.assertEqual((policy["selected"], policy["min_speedup"]), ("fast", 1.0))
        for change in (dict(next16_ns=[[101]*7]*3), dict(peak_bytes=51), dict(outputs=["0"*64]*3)):
            changed = deepcopy(report)
            changed["runs"][10].update(change)
            self.assertEqual(select(changed, 3, min_speedup=1)["selected"], "original")

    def test_custom_threshold_for_all_panels(self):
        for report in (decoder(), fixture()):
            self.assertEqual(select(report, 3, min_speedup=1.12)["selected"], "original")
            self.assertEqual(select(report, 3, min_speedup=1.1)["selected"], "fast")
            for bad in (True, 0.99, float("nan"), float("inf"), "1"):
                with self.assertRaisesRegex(ValueError, "speedup"):
                    select(report, 3, min_speedup=bad)

    def test_fixed_stream_compares_only_physical_plans(self):
        report = decoder()
        for item in report["artifacts"].values():
            item["direct_stream"] = dict(turns=16, cpu_placement="inherit")
        with self.assertRaisesRegex(ValueError, "observed placement"):
            select(report, 3)
        for row in report["runs"]:
            row["runtime"] = dict(cpu_placement="inherit", launcher=[0, 1], active=[0, 1], stream_turns=16)
        self.assertEqual(select(report, 3)["selected"], "fast")
        bad = deepcopy(report)
        bad["artifacts"]["fast"]["direct_stream"]["turns"] = 1
        with self.assertRaisesRegex(ValueError, "identical"):
            select(bad, 3)
        bad = deepcopy(report)
        bad["runs"][-1]["runtime"]["stream_turns"] = 1
        with self.assertRaisesRegex(ValueError, "turns"):
            select(bad, 3)

    def test_same_graph_stream_profiles(self):
        for report in (fixture(), decoder()):
            items = report["artifacts"]
            for name, turns in zip(items, (1, 16, 4), strict=True):
                items[name] = dict(items["original"], direct_stream=dict(turns=turns, cpu_placement="inherit"))
            policy = select(report, 3)
            self.assertEqual(policy["artifact"]["direct_stream"]["turns"], 16)
            for bad in (None, dict(turns=1, cpu_placement="inherit"), dict(turns=True, cpu_placement="pair"),
                        dict(turns=17, cpu_placement="pair"), dict(turns=4, cpu_placement="global")):
                changed = deepcopy(report)
                changed["artifacts"]["fast"]["direct_stream"] = bad
                with self.assertRaises(ValueError):
                    select(changed, 3)
            items["fast"]["manifest_sha256"] = "b"*64
            with self.assertRaisesRegex(ValueError, "identical"):
                select(report, 3)

    def test_verify_observed_affinity_for_every_profile_and_repeat(self):
        for report in (fixture(), decoder()):
            items = report["artifacts"]
            for name, turns in zip(items, (1, 16, 4), strict=True):
                mode = "pair" if name == "fast" else "inherit"
                items[name] = dict(items["original"], direct_stream=dict(turns=turns, cpu_placement=mode))
            for row in report["runs"]:
                profile = items[row["name"]]["direct_stream"]
                mode = profile["cpu_placement"]
                state = dict(cpu_placement=mode, launcher=[0, 1, 2], active=[0, 1, 2], stream_turns=profile["turns"])
                if mode == "pair":
                    state.update(active=[0, 2], topology=[[0, 0], [0, 1]])
                row["runtime"] = state
            self.assertEqual(select(report, 3)["selected"], "fast")
            for change in (dict(active=[0, 3]), dict(active=[0, 0]), dict(active=[True, 2]),
                           dict(launcher=[0, 2]), dict(topology=[[0, 0], [0, 0]]), dict(stream_turns=2)):
                bad = deepcopy(report)
                next(r for r in reversed(bad["runs"]) if r["name"] == "fast")["runtime"].update(change)
                with self.assertRaisesRegex(ValueError, "placement|turns"):
                    select(bad, 3)
            legacy = deepcopy(report)
            for row in legacy["runs"]:
                row.pop("runtime")
            with self.assertRaisesRegex(ValueError, "incomparable"):
                select(report, 3, repeats=[legacy])

    def test_phase_floors(self):
        report = decoder()
        policy = select(report, 3)
        self.assertEqual(policy["selected"], "fast")
        self.assertEqual(policy["schema"], "graph-decoder-v1")
        report["runs"][10]["next16_ns"][2] = [101]*7
        self.assertEqual(select(report, 3)["selected"], "original")

    def test_repeat_must_confirm_same_phase(self):
        report = decoder()
        changed = deepcopy(report)
        for row in changed["runs"]:
            if row["name"] == "fast":
                row["first_ns"], row["next16_ns"] = row["next16_ns"], row["first_ns"]
        self.assertEqual(select(changed, 3)["selected"], "fast")
        self.assertEqual(select(report, 3, repeats=[changed])["selected"], "original")
        report["runs"][6:] = changed["runs"][6:]
        policy = select(report, 3)
        self.assertEqual(policy["selected"], "original")
        self.assertEqual(policy["scores"]["holdout"]["fast"]["failures"], ["inconsistent_phase"])

    def test_decoder_has_no_extra_library_slots(self):
        report = decoder()
        report["artifacts"]["fast"]["extra_library_sha256"] = ["a"*64]
        with self.assertRaisesRegex(ValueError, "unexpected library"):
            select(report, 3)

    def test_reject_incomplete_decoder(self):
        for field, value in (("generated", 16), ("prompt_lengths", [1, 1, 1])):
            with self.assertRaises(ValueError):
                select(dict(decoder(), **{field: value}), 3)
        report = decoder()
        del report["runs"][2]["next16_ns"]
        with self.assertRaises(ValueError):
            select(report, 3)


def burst():
    r = fixture()
    r.update(schema="burst-replay-v1", scheduler="round-robin",
             profiles=[dict(lengths=[2, 3, n, 4], generated=6) for n in (1, 3, 7)])
    for artifact, w in zip(r["artifacts"].values(), (1, 2, 4)):
        del artifact["library_sha256"]
        artifact.update(graph_sha256="a"*64, width=w, slot_mib=3, session_mib=3*w)
    for row in r["runs"]:
        width = r["artifacts"][row["name"]]["width"]
        peak = width if width > 1 else 0
        row["bindings"] = [dict(prefill=peak, decode=peak) for _ in range(3)]
        row["completion_ns"] = [[[10, 20, 30, n] for n in series] for series in row["latency_ns"]]
    return r


class BurstSelection(TestCase):
    def test_all_slots_and_confirmation(self):
        r = burst()
        policy = select(r, 6)
        self.assertEqual(policy["selected"], "fast")
        self.assertEqual(policy["artifact"]["session_mib"], 6)
        self.assertEqual(policy["scheduler"], "round-robin")
        self.assertEqual(select(r, 5)["selected"], "original")
        r["runs"][-2]["bindings"][0]["decode"] = 0
        self.assertEqual(select(r, 6)["selected"], "original")

    def test_tail_regression(self):
        r = burst()
        row = r["runs"][1]
        for i in range(2):
            row["completion_ns"][0][i][-1] = row["latency_ns"][0][i] = 200
        policy = select(r, 12)
        self.assertEqual(policy["selected"], "original")
        self.assertEqual(policy["scores"]["screen"]["fast"]["failures"], ["p95"])

    def test_invalid_timing_and_identity(self):
        for path, value in [(("runs", 0, "completion_ns", 0, 0, 3), 1),
                            (("artifacts", "fast", "session_mib"), 3),
                            (("artifacts", "fast", "graph_sha256"), "f"*64),
                            (("runs", 1, "bindings", 1, "prefill"), 4),
                            (("scheduler",), "unknown")]:
            r = burst()
            item = r
            for k in path[:-1]:
                item = item[k]
            item[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                select(r, 12)


class MatrixSelection(TestCase):
    def matrix(self):
        report = burst()
        report["schema"] = "matrix-replay-v1"
        for item in report["artifacts"].values():
            item.update(row_range=[1, 7], deployment_sha256="a"*64)
        for profile in report["profiles"]:
            del profile["generated"]
        for row in report["runs"]:
            row["bindings"] = [dict(forward=peak["prefill"]) for peak in row["bindings"]]
        return report

    def test_single_phase_and_budget(self):
        report = self.matrix()
        policy = select(report, 6)
        self.assertEqual((policy["schema"], policy["selected"]), ("graph-matrix-v1", "fast"))
        self.assertEqual(select(report, 5)["selected"], "original")
        report["runs"][1]["bindings"][0]["forward"] = 0
        self.assertEqual(select(report, 6)["selected"], "original")

    def test_bad_row_profiles_and_bindings(self):
        for profile in (dict(lengths=[1]*4), dict(lengths=[1, 8, 2, 4]), dict(lengths=[2, 4, 5, 6]),
                        dict(lengths=[1, 2, 3, 4], generated=4)):
            r = self.matrix()
            r["profiles"][0] = profile
            with self.assertRaises(ValueError):
                select(r, 12)
        r = self.matrix()
        r["runs"][0]["bindings"][0] = dict(prefill=0, decode=0)
        with self.assertRaises(ValueError):
            select(r, 12)
