import unittest

from axonmill.compilers.select_batch import screen


def report():
    identity = dict.fromkeys(("graph_sha256", "worker_sha256", "host_sha256",
                              "weights_sha256", "diagnostic_sha256"), "a"*64)
    return dict(**identity, hardware="gpu", session_mib=4, widths=[1, 2, 4],
                shared_requests=[dict(prefill=w, decode=w) for w in (0, 2, 4)],
                trials=[dict(prompt_lengths=[1, n, 3, 4], generated=4, output_sha256="b"*64,
                             orders=[[0, 1, 2], [1, 2, 0], [2, 0, 1]],
                             burst_ms=[[10, 20, 30], [8, 9, 10], [4, 5, 6]]) for n in (2, 8)])


class Selection(unittest.TestCase):
    def test_width_policy_binds_ordered_bursts(self):
        from axonmill.compilers.select_batch import validate_workloads
        r = report()
        bursts = [dict(prompt_lengths=t["prompt_lengths"], generated=t["generated"]) for t in r["trials"]]
        panel = dict(schema="decoder-width-workloads-v1", bursts=bursts)
        r["workloads_sha256"] = validate_workloads(panel)
        self.assertEqual(screen(r, 16)["workloads_sha256"], r["workloads_sha256"])
        r["trials"].reverse()
        with self.assertRaisesRegex(ValueError, "different decoder width"):
            screen(r, 16)
        for bad in (dict(panel, bursts=bursts[:1]*2), dict(panel, schema="other"),
                    dict(panel, bursts=[*bursts, dict(prompt_lengths=[False], generated=1)])):
            with self.assertRaises(ValueError):
                validate_workloads(bad)

    def test_fixed_capacity_charges_every_candidate_for_all_slots(self):
        r = dict(report(), task="forward", max_sessions=6, scheduler="interactive", device_sha256="f"*64)
        def narrow(candidates):
            self.assertEqual([c.session_mib for c in candidates], [24, 24, 24])
            return "2"
        chosen = screen(r, 24, selector=narrow)
        self.assertEqual(chosen["schema"], "graph-batch-fixed-v1")
        self.assertEqual(chosen["device_sha256"], "f"*64)
        self.assertEqual(chosen["scheduler"], "interactive")
        for update in (dict(scheduler="unknown"), dict(device_sha256="not-a-device")):
            with self.assertRaises(ValueError):
                screen(dict(r, **update), 24)
        self.assertEqual((chosen["batch_size"], chosen["max_sessions"], chosen["total_session_mib"]),
                         (2, 6, 24))
        with self.assertRaises(ValueError):
            screen(r, 23)
        for cap in (None, True, 3, 65, 4.0):
            with self.assertRaises(ValueError):
                screen(dict(r, max_sessions=cap), 512)
        self.assertEqual(screen(report(), 16)["schema"], "graph-batch-v1")

    def test_operator_coverage(self):
        r = report()
        r.update(task="diffuse", max_sessions=4, shared_requests=[dict(denoise=w) for w in (0, 2, 4)])
        for trial in r["trials"]:
            trial["steps"] = trial.pop("prompt_lengths")
            del trial["generated"]
        required = ("gemm", "attention")
        with self.assertRaises(ValueError):
            screen(r, 16, require_shared=required)
        r["operator_widths"] = [dict(gemm=w, attention=min(w, 2)) for w in (0, 2, 4)]
        self.assertEqual(screen(r, 16)["batch_size"], 4)
        self.assertEqual(screen(r, 16, require_shared=required)["batch_size"], 2)
        with self.assertRaises(ValueError):
            screen(r, 16, require_shared=["unknown"])
        with self.assertRaises(ValueError):
            screen(dict(r, task="diffuse-worker-comparison"), 16)
        r["operator_widths"][1]["attention"] = 0
        self.assertEqual(screen(r, 16, require_shared=required)["batch_size"], 1)
        for invalid in (True, 1, 5, -1):
            r["operator_widths"][2]["attention"] = invalid
            with self.assertRaises(ValueError):
                screen(r, 16)

    def test_phase_specific_coverage(self):
        r = report()
        r["operator_widths"] = [{"prefill.rms": n, "decode.rms": min(3, n)} for n in (0, 2, 4)]
        with self.assertRaises(ValueError):
            screen(r, 16, require_shared=["prefill.rms"])
        for trial in r["trials"]:
            trial["binding_widths"] = [dict(ops) for ops in r["operator_widths"]]
        r["trials"][0]["binding_widths"][2]["decode.rms"] = 4
        self.assertEqual(screen(r, 16, require_shared=["prefill.rms"])["batch_size"], 4)
        p = screen(r, 16, require_shared=["prefill.rms", "decode.rms"])
        self.assertEqual(p["batch_size"], 2)
        self.assertEqual(p["operator_widths"], r["operator_widths"][1])
        r["operator_widths"] = [{"rms": n} for n in (0, 2, 4)]
        with self.assertRaises(ValueError):
            screen(r, 16)

    def test_binding_summary(self):
        r = report()
        r["operator_widths"] = [{"decode.rms": w} for w in (0, 2, 4)]
        r["diagnostic_operator_widths"] = [{"decode.rms": w} for w in (0, 2, 3)]
        first, second = r["trials"]
        for t in (first, second):
            t["binding_widths"] = [dict(ops) for ops in r["operator_widths"]]
        self.assertEqual(screen(r, 16, require_shared=["decode.rms"])["batch_size"], 4)
        for invalid in ({"decode.rms": 3}, {"decode.rms": 5}, {"decode.rms": 4.0}, {}):
            second["binding_widths"][2] = invalid
            with self.assertRaises(ValueError):
                screen(r, 16)
        del second["binding_widths"]
        with self.assertRaises(ValueError):
            screen(r, 16)

    def test_fixed_admission(self):
        r = report()
        r.update(task="diffuse", max_sessions=4, shared_requests=[dict(denoise=w) for w in (0, 2, 4)])
        for trial in r["trials"]:
            trial["steps"] = trial.pop("prompt_lengths")
            del trial["generated"]
        with self.assertRaises(ValueError):
            screen(r, 15)
        p = screen(r, 16)
        self.assertEqual((p["schema"], p["batch_size"]), ("denoiser-batch-v1", 4))
        for trial in r["trials"]:
            trial["burst_ms"][1:] = [[10, 19.8, 29], [10, 19.9, 29]]
        p = screen(r, 16)
        self.assertEqual((p["batch_size"], p["total_session_mib"]), (1, 16))
        r["trials"][0]["steps"][0] = 51
        with self.assertRaises(ValueError):
            screen(r, 16)

    def test_budget(self):
        for budget, width in [(4, 1), (15, 2), (16, 4)]:
            policy = screen(report(), budget)
            self.assertEqual(policy["schema"], "graph-batch-v1")
            self.assertEqual(policy["batch_size"], width)
            self.assertEqual(policy["max_session_mib"], budget)
            self.assertEqual(policy["total_session_mib"], width*4)
        with self.assertRaises(ValueError):
            screen(report(), 3)

    def test_median_alone_is_insufficient(self):
        r = report()
        r["trials"][1]["burst_ms"][2] = [11, 9, 31]
        self.assertEqual(screen(r, 16)["batch_size"], 2)
        r["trials"][0]["burst_ms"][1] = [40, 40, 40]
        self.assertEqual(screen(r, 16)["batch_size"], 1)

    def test_incomplete_or_invalid(self):
        for change in (lambda x: x["trials"].pop(),
                       lambda x: x["trials"][0]["orders"][0].pop(),
                       lambda x: x["trials"][1]["burst_ms"][2].append(1),
                       lambda x: x["shared_requests"][2].update(decode=0),
                       lambda x: x.update(diagnostic_sha256=""),
                       lambda x: x["trials"][1].update(orders=[[0, 1, 2]]*3),
                       lambda x: x["trials"][0]["orders"][0].__setitem__(0, False),
                       lambda x: x.update(session_mib=True)):
            r = report()
            change(r)
            with self.assertRaises(ValueError):
                screen(r, 16)
