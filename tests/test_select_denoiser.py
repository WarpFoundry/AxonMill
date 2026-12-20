from unittest import TestCase

from axonmill.compilers.select_denoiser import select


def evidence():
    identity = dict(hardware="gpu", weights_sha256="a"*64, host_sha256="b"*64)
    plans = ["c"*64, "d"*64]
    report = dict(**identity, task="diffuse-plan-comparison", plans_sha256=plans,
                  logical_sha256="e"*64, diagnostic_sha256="f"*64, worker_sha256="0"*64,
                  widths=[2, 2], max_sessions=4, session_mib=[4, 5],
                  shared_requests=[{"denoise": 2}, {"denoise": 2}],
                  trials=[dict(steps=[1, n], output_sha256="1"*64,
                               orders=[[0, 1], [1, 0]]*2,
                               burst_ms=[[10, 10, 10, 10], [8, 8, 8, 8]]) for n in (2, 3)])
    proof = dict(**identity, rgb_sha256="2"*64, steps=[1, 2], widths=[1, 2, 2],
                 states=[["3"*64], ["4"*64, "5"*64]],
                 deployments=[dict(graph_sha256=g, worker_sha256="0"*64, probe_sha256="6"*64)
                              for g in [plans[0], *plans]])
    return report, proof


class PlanSelection(TestCase):
    def test_reserve_all_sessions(self):
        report, proof = evidence()
        for budget, best in ((20, 1), (19, 0)):
            result = select(report, proof, budget)
            self.assertEqual(result["graph_sha256"], report["plans_sha256"][best])
            self.assertEqual(result["total_session_mib"], (16, 20)[best])
        with self.assertRaises(ValueError):
            select(report, proof, 15)

    def test_reject_invalid_or_unmatched_evidence(self):
        for change in (
                lambda r, p: p.update(hardware="another"),
                lambda r, p: p["states"][1].pop(),
                lambda r, p: p["deployments"][0].update(probe_sha256="7"*64),
                lambda r, p: p["deployments"][1].update(worker_sha256="8"*64),
                lambda r, p: p["deployments"][2].update(graph_sha256="9"*64),
                lambda r, p: p["widths"].pop(),
                lambda r, p: r.update(widths=[1, 2]),
                lambda r, p: r.update(task="diffuse-worker-comparison"),
                lambda r, p: r["trials"][0]["burst_ms"][1].pop(),
                lambda r, p: r["trials"].pop(),
                lambda r, p: r["shared_requests"][1].update(denoise=True)):
            report, proof = evidence()
            change(report, proof)
            with self.assertRaises(ValueError):
                select(report, proof, 20)

    def test_each_workload_requires_gain_and_majority(self):
        for samples in ([9.9]*4, [12]*4, [1, 1, 11, 11]):
            report, proof = evidence()
            report["trials"][1]["burst_ms"][1] = samples
            self.assertEqual(select(report, proof, 20)["selected"], "control")
