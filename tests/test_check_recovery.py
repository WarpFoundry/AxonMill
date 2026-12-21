import unittest

from axonmill.compilers.check_recovery import verify


def fixture():
    tasks = ["small", "large"]
    models = {k: dict(ids=[i]*17, vocab=2048) for i, k in enumerate("ab")}
    binding = dict(hardware="cuda", length=32, token_start=1024, decode=16, models=models)
    package = dict(tasks=tasks, reserved_mib=2000)

    def pair(start):
        return {t: dict(ids=[i]*17, turns=list(range(start+i, start+i+34, 2))) for i, t in enumerate(tasks)}

    states = [dict(state=name, bound_sessions=count, acknowledged_sessions=count,
                   recovery=None if ms is None else dict(consecutive_failures=1, retry_after_ms=ms))
              for name, count, ms in (("busy", 2, None), ("backoff", 0, 250),
                                      ("unloaded", 0, 0), ("ready", 0, None))]
    failures = [dict(task=t, kind="worker_failure", retry_after_ms=245) for t in tasks]
    return binding, package, dict(tasks=tasks, hardware="cuda", length=32, token_start=1024,
                                  changed_worker=True, recovery_ms=825, observed_mib=[1794, 0, 1794],
                                  states=states, failures=failures, before=pair(1), after=pair(40))


class Recovery(unittest.TestCase):
    def test_recovery(self):
        self.assertEqual(verify(*fixture())["matched_tokens"], 68)

    def test_incomplete_recovery(self):
        mutations = [
            lambda r: r.update(changed_worker=False),
            lambda r: r.update(observed_mib=[1794, 1, 1794]),
            lambda r: r["states"][0].update(acknowledged_sessions=1),
            lambda r: r["states"][1].update(bound_sessions=1),
            lambda r: r["states"][3].update(recovery=r["states"][2]["recovery"]),
            lambda r: r["failures"].pop(),
            lambda r: r["failures"][1].update(retry_after_ms=0),
            lambda r: r["after"]["small"].update(ids=[1]*17),
            lambda r: r.update(after=r["before"]),
        ]
        for i, mutate in enumerate(mutations):
            binding, package, record = fixture()
            mutate(record)
            with self.subTest(i=i), self.assertRaises(ValueError):
                verify(binding, package, record)
