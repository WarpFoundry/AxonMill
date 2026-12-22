from unittest import TestCase

from axonmill.compilers.select_decoder import qualify, qualify_replays, route, select


def report(lengths):
    samples = [dict(pair=i, mode=m, first_ms=t, next16_ms=16*t)
               for i in range(24) for m, t in
               ([("baseline", 10), ("candidate", 8)][::1 if i % 2 == 0 else -1])]
    return dict(task="decoder-plan-comparison", hardware="gpu", host_sha256="0"*64,
                sdk_sha256="1"*64, logical_sha256="2"*64, plans_sha256=["3"*64, "4"*64],
                session_mib=[2, 3], physical_nodes=[dict(prefill=4, decode=4), dict(prefill=3, decode=3)],
                files_sha256={"worker": "5"*64, "weights.bin": "6"*64},
                workers_sha256=dict(baseline="5"*64, candidate="5"*64),
                diagnostic=dict(width=32, positions=max(lengths)+1, ids=[1, 2], logits_sha256="7"*64),
                reports={str(n): dict(ids=list(range(17)), top8_sha256="8"*64,
                                      samples=[s.copy() for s in samples]) for n in lengths})


class DecoderSelection(TestCase):
    def test_order_regression_blocks_only_the_affected_length(self):
        a, b = (dict(report([4, 8]), token_start=n) for n in (0, 8))
        for row in b["reports"]["4"]["samples"]:
            if row["mode"] == "candidate" and row["pair"] % 2 and row["pair"] < 16:
                row["next16_ms"] = 170
        choice = route(a, b, 5)
        self.assertEqual(choice["lengths"], [8])
        details = choice["screening"]["results"]["4"]
        self.assertEqual(details["rejected"], ["decode.candidate_first"])
        self.assertEqual(details["phases"]["decode"]["pooled"]["wins"], 16)
        fallback = route(a, b, 2, fallback_control=True)
        self.assertEqual(fallback["screening"], choice["screening"])
        self.assertEqual(fallback["route_session_mib"], 5)

    def test_route_requires_disjoint_prompts_and_both_phases(self):
        a = dict(report([4, 8]), token_start=0)
        b = dict(report([4, 8]), token_start=8)
        self.assertEqual(route(a, b, 5)["lengths"], [4, 8])
        for row in b["reports"]["4"]["samples"]:
            if row["mode"] == "candidate":
                row["next16_ms"] = 165
        self.assertEqual(route(a, b, 5)["lengths"], [8])
        for row in a["reports"]["8"]["samples"]:
            if row["mode"] == "candidate":
                row["first_ms"] = 11
        with self.assertRaisesRegex(ValueError, "retain control"):
            route(a, b, 5)

    def test_cyclic_prompt_capacity_and_disjoint_ranges(self):
        a, b = (dict(report([16, 65]), token_start=start, token_period=16, capacity=81)
                for start in (0, 16))
        for panel in (a, b):
            panel["diagnostic"]["positions"] = 17
        self.assertEqual(route(a, b, 5)["lengths"], [16, 65])
        for change in (dict(capacity=80), dict(capacity=82), dict(token_start=15),
                       dict(token_start=17), dict(token_period=True), dict(token_period=0),
                       dict(token_period=8), dict(token_period=17), dict(token_period=None)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                route(a, dict(b, **change), 5)
        del b["token_period"]
        with self.assertRaises(ValueError):
            route(a, b, 5)

    def test_control_fallback_is_bound_and_fail_closed(self):
        for width in (1, 4):
            a, b = (dict(report([4, 8]), token_start=n, batch_size=width) for n in (0, 8))
            def choose(budget):
                return route(a, b, budget, shared_worker=True, fallback_control=True)
            self.assertEqual(choose(3*width)["lengths"], [4, 8])
            fallback = choose(2*width)
            self.assertEqual(fallback["selected"], "control")
            self.assertEqual(fallback["total_session_mib"], 2*width)
            self.assertEqual(fallback["graph_sha256"], a["plans_sha256"][0])
            self.assertEqual(fallback["host_sha256"], a["host_sha256"])
            self.assertEqual(fallback["screened_lengths"], [4, 8])
            with self.assertRaises(ValueError):
                choose(width)
            for panel in b["reports"].values():
                for row in panel["samples"]:
                    if row["mode"] == "candidate":
                        row["first_ms"] = 12
            self.assertEqual(choose(3*width)["screened_lengths"], [])
            b["token_start"] = 4
            with self.assertRaisesRegex(ValueError, "overlapping"):
                choose(3*width)

    def test_shared_session_budget(self):
        a = dict(report([4, 8]), token_start=0)
        b = dict(report([4, 8]), token_start=8)
        policy = route(a, b, 3, shared_worker=True)
        self.assertEqual(policy["schema"], "decoder-shared-lengths-v1")
        self.assertEqual(policy["total_session_mib"], 3)
        self.assertEqual(policy["lengths"], route(a, b, 5)["lengths"])
        with self.assertRaises(ValueError):
            route(a, b, 2, shared_worker=True)

    def test_qualify_bursts(self):
        a, b = (dict(report([4, 8]), token_start=n) for n in (0, 8))
        policy = route(a, b, 3, shared_worker=True)

        def trial(n):
            return dict(prompt_lengths=[4, 8, n], profiles=["candidate", "candidate", "control"], generated=17,
                        orders=[[0, 1], [1, 0]]*5, burst_ms=[[10]*10, [8]*10],
                        verified_sha256="a"*64, output_sha256="a"*64)

        replay = dict(task="decoder-shared-bursts-v1", shared_sha256="b"*64,
                      policy=policy, trials=[trial(1), trial(2)])
        chosen = qualify(policy, replay)
        self.assertEqual(chosen["graph_sha256"], "b"*64)
        self.assertEqual(chosen["total_session_mib"], 3)
        other = dict(replay, trials=[trial(1), trial(2)])
        other["trials"][0]["burst_ms"][1] = [9]*10
        self.assertEqual(qualify_replays(policy, [replay, other])["selected"], "shared")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            qualify_replays(policy, [replay, replay])
        with self.assertRaisesRegex(ValueError, "different shared"):
            qualify_replays(policy, [replay, dict(other, shared_sha256="c"*64)])
        inconsistent = dict(trial(1), output_sha256="c"*64, verified_sha256="c"*64)
        with self.assertRaisesRegex(ValueError, "different generated"):
            qualify_replays(policy, [replay, dict(other, trials=[inconsistent, trial(2)])])
        for samples in ([12]*10, [7]*5+[11]*5):
            replay["trials"][1]["burst_ms"][1] = samples
            chosen = qualify(policy, replay)
            self.assertEqual(qualify_replays(policy, [other, replay])["selected"], "control")
            self.assertEqual(chosen["graph_sha256"], "3"*64)
            self.assertEqual(chosen["total_session_mib"], 2)
        for change in (dict(verified_sha256="c"*64), dict(profiles=["control"]*2),
                       dict(prompt_lengths=[4, 8, 1]), dict(orders=[[0, 1]]*10),
                       dict(burst_ms=[[1]*10, [float("nan")]*10]), dict(generated=1)):
            with self.assertRaises(ValueError):
                qualify(policy, dict(replay, trials=[trial(1), dict(trial(2), **change)]))
        with self.assertRaises(ValueError):
            qualify(policy, dict(replay, policy=dict(policy, hardware="other")))

    def test_device_budget(self):
        a, b = (dict(report([4, 8]), token_start=n) for n in (0, 8))
        with self.assertRaisesRegex(ValueError, "device"):
            route(a, b, 5, max_device_mib=1000)
        for panel in (a, b):
            panel["device_reservation"] = dict(resident_mib=449, work_mib=16)
        self.assertEqual(route(a, b, 5, max_device_mib=935)["total_device_mib"], 935)
        with self.assertRaisesRegex(ValueError, "device budget"):
            route(a, b, 5, max_device_mib=934)
        fallback = route(a, b, 5, max_device_mib=467, fallback_control=True)
        self.assertEqual((fallback["selected"], fallback["route_device_mib"],
                          fallback["total_device_mib"]), ("control", 935, 467))
        with self.assertRaisesRegex(ValueError, "device budget"):
            route(a, b, 5, max_device_mib=466, fallback_control=True)
        self.assertEqual(route(a, b, 5, shared_worker=True)["total_device_mib"], 468)
        a["batch_size"] = b["batch_size"] = 4
        self.assertEqual(route(a, b, 12, shared_worker=True, max_device_mib=525)["total_device_mib"], 525)
        b["device_reservation"]["resident_mib"] += 1
        with self.assertRaisesRegex(ValueError, "changed device"):
            route(a, b, 12, shared_worker=True)

    def test_batched_shared_route(self):
        a, b = (dict(report([4, 8]), batch_size=4, token_start=n) for n in (0, 8))
        for other, budget in ((dict(b, batch_size=2), 12), (b, 11)):
            with self.assertRaises(ValueError):
                route(a, other, budget, shared_worker=True)
        with self.assertRaises(ValueError):
            route(a, b, 20)
        policy = route(a, b, 12, shared_worker=True)
        self.assertEqual(policy["total_session_mib"], 12)
        trials = [dict(prompt_lengths=[4, 8, n, n], profiles=["candidate"]*2+["control"]*2,
                       projection_peaks=dict(control=2, candidate=2), generated=17,
                       orders=[[0, 1], [1, 0]]*5, burst_ms=[[10]*10, [8]*10],
                       verified_sha256="a"*64, output_sha256="a"*64, serial_sha256="a"*64)
                  for n in (1, 2)]
        replay = dict(task="decoder-shared-bursts-v1", shared_sha256="b"*64,
                      policy=policy, trials=trials)
        chosen = qualify(policy, replay)
        self.assertEqual(chosen["schema"], "graph-routed-plan-v1")
        self.assertEqual(chosen["selected"], "shared")
        rule = route(a, b, 12, shared_worker=True, shared_attention=True)
        self.assertEqual(rule["schema"], "decoder-attention-v1")
        with self.assertRaisesRegex(ValueError, "per-request"):
            route(a, b, 12, shared_worker=True, shared_attention=True, unanimous=True)
        evidence = dict(replay, policy=rule)
        self.assertEqual(qualify(rule, evidence)["selected"], "control")
        tail = dict(phase="decode", control=2, candidate=2, launches=480)
        trials[0]["mixed_attention_tails"] = [tail]
        self.assertEqual(qualify(rule, evidence)["selected"], "control")
        with self.assertRaisesRegex(ValueError, "unexpected cross-plan"):
            qualify(policy, replay)
        trials[1]["mixed_attention_tiles"] = [tail]
        with self.assertRaisesRegex(ValueError, "attention_tile"):
            qualify(rule, evidence)
        trials[1]["mixed_attention_tiles"] = [dict(tail, phase="prefill")]
        self.assertEqual(qualify(rule, evidence)["selected"], "shared")
        del trials[0]["mixed_attention_tails"], trials[1]["mixed_attention_tiles"]
        for t in trials:
            t["projection_peaks"]["candidate"] = 0
        self.assertEqual(qualify(policy, replay)["total_session_mib"], 8)
        joint = dict(phase="decode", control=2, candidate=2, launches=128)
        trials[0]["mixed_projections"] = [joint]
        accepted = qualify(policy, replay)
        self.assertEqual(accepted["selected"], "shared")
        self.assertEqual(accepted["burst_metrics"][0]["verified_mixed_launches"], 128)
        for invalid in ([], [joint, joint], [dict(joint, candidate=3)], [dict(joint, control=0)],
                        [dict(joint, launches=True)], [dict(joint, phase="unknown")]):
            trials[0]["mixed_projections"] = invalid
            with self.assertRaisesRegex(ValueError, "mixed projection"):
                qualify(policy, replay)
        del trials[0]["mixed_projections"]
        trials[0]["projection_peaks"]["candidate"] = 3
        with self.assertRaises(ValueError):
            qualify(policy, replay)
        trials[0]["projection_peaks"]["candidate"] = 2
        trials[0]["serial_sha256"] = "c"*64
        with self.assertRaises(ValueError):
            qualify(policy, replay)

    def test_unanimous_batches(self):
        a, b = (dict(report([4, 8]), batch_size=2, token_start=n) for n in (0, 8))
        policy = route(a, b, 6, shared_worker=True, unanimous=True)
        self.assertEqual(policy["schema"], "decoder-unanimous-v1")
        with self.assertRaises(ValueError):
            route(dict(a, batch_size=1), dict(b, batch_size=1), 6, shared_worker=True, unanimous=True)
        trials = [dict(prompt_lengths=[4, n, 8, 4], profiles=["candidate", "control", "candidate", "control"],
                       projection_peaks=dict(control=2, candidate=2), generated=17, opening_batches=[[0, 2], [1, 3]],
                       orders=[[0, 1], [1, 0]]*5, burst_ms=[[10]*10, [8]*10],
                       verified_sha256="a"*64, output_sha256="a"*64, serial_sha256="a"*64)
                  for n in (1, 2)]
        replay = dict(task="decoder-shared-bursts-v1", shared_sha256="b"*64, policy=policy, trials=trials)
        self.assertEqual(qualify(policy, replay)["selected"], "shared")
        # A second prompt distribution that never ran the candidate cannot qualify it.
        fallback = dict(trials[0], prompt_lengths=[4, 1, 8, 1], opening_batches=[[0, 1], [2, 3]],
                        profiles=["control"]*4, projection_peaks=dict(control=2, candidate=0))
        result = qualify(policy, dict(replay, trials=[trials[1], fallback]))
        self.assertEqual(result["selected"], "control")
        self.assertEqual([m["verified_candidate_requests"] for m in result["burst_metrics"]], [2, 0])
        for batches in ([], [[0, 1], [2, 3]], [[0, 2], [1, 1]], [[0, 2]], [[0, 2, 3], [1]],
                        [[0, 2], [1, -1]], [[False, 2], [1, 3]]):
            trials[0]["opening_batches"] = batches
            with self.assertRaises(ValueError):
                qualify(policy, replay)

    def test_reject_invalid_route(self):
        a = dict(report([4, 8]), token_start=0)
        b = dict(report([4, 8]), token_start=8)
        for other in (dict(b, token_start=7), dict(b, token_start=26),
                      dict(report([4, 6]), token_start=8), dict(b, sdk_sha256="a"*64)):
            with self.assertRaises(ValueError):
                route(a, other, 5)
        with self.assertRaises(ValueError):
            route(a, b, 4)
        with self.assertRaises(ValueError):
            route(a, b, 5, additional=[b])

    def test_multiple_lengths_and_budget(self):
        a, b = report([4, 8]), report([6, 10])
        chosen = select(a, b, 3)
        self.assertEqual(chosen["graph_sha256"], "4"*64)
        self.assertEqual(chosen["candidate_metrics"]["10"]["decode"],
                         dict(speedup=1.25, wins=24, pairs=24))
        self.assertEqual(select(a, b, 2)["selected"], "control")
        with self.assertRaises(ValueError):
            select(a, b, 1)

    def test_additional_panel_can_veto(self):
        a, b, c = report([4, 8]), report([6, 10]), report([5, 7])
        for row in c["reports"]["5"]["samples"]:
            if row["mode"] == "candidate":
                row["first_ms"] = 11
        self.assertEqual(select(a, b, 3, additional=[c])["selected"], "control")
        with self.assertRaises(ValueError):
            select(a, b, 3, additional=[c, b])

    def test_one_failed_phase_disqualifies(self):
        for field in ("first_ms", "next16_ms"):
            for bad in (12, 24):
                a, b = report([4, 8]), report([6, 10])
                for row in b["reports"]["10"]["samples"]:
                    if row["mode"] == "candidate" and row["pair"] < bad:
                        row[field] = 11 if field == "first_ms" else 170
                self.assertEqual(select(a, b, 3)["selected"], "control")

    def test_invalid_proof_or_timing(self):
        for mutate in (
                lambda r: r.update(hardware="different"),
                lambda r: r["plans_sha256"].reverse(),
                lambda r: r["workers_sha256"].update(candidate="a"*64),
                lambda r: r["diagnostic"].update(positions=1),
                lambda r: r["reports"]["6"].update(top8_sha256=""),
                lambda r: r["reports"]["6"]["ids"].pop(),
                lambda r: r["reports"]["6"]["samples"].pop(),
                lambda r: r["reports"]["6"]["samples"][0].update(mode="candidate"),
                lambda r: r["reports"]["6"]["samples"][1].update(first_ms=float("nan"))):
            a, b = report([4, 8]), report([6, 10])
            mutate(b)
            with self.assertRaises(ValueError):
                select(a, b, 3)
        with self.assertRaises(ValueError):
            select(report([4, 6]), report([6, 10]), 3)
