import unittest

from axonmill.compilers.service_pair import audit, repeat


def fixture():
    models = {t: dict(peak_mib=512, graph_sha256=t*64, weights_sha256=t*64,
                      vocab=2048, ids=[i]*17) for i, t in enumerate("ab")}
    binding = dict(hardware="gpu", length=32, token_start=1024, decode=16, models=models)
    files = {"worker": "c"*64, "muxrt_model.json": "d"*64}
    separate = {t: dict(sessions=1, reserved_mib=512, files={**files, "weights.bin": t*64}) for t in models}
    shared = {"graph-group": dict(sessions=2, reserved_mib=800,
                                  files={**files, "weights0.bin": "a"*64, "weights1.bin": "b"*64})}

    def sample(i, width):
        def response(t, offset):
            steps = [[k+1, 10*k+1, 10*k+1+width] for k in range(i*34+offset, (i+1)*34, 2)]
            return dict(ids=models[t]["ids"].copy(), elapsed_ns=330000+width*1000, steps=steps)
        return dict(elapsed_ns=340000+width*1000, responses=dict(a=response("a", 0), b=response("b", 1)))

    def trial(group):
        memory = [700] if group else [450, 450]
        return dict(shared=group, before_mib=memory, after_mib=memory,
                    samples=[sample(i, 5 if group else 8) for i in range(32)])

    return binding, dict(hardware="gpu", length=32, token_start=1024, tasks=list("ab"),
                         host_sha256="f"*64, graphs={t: t*64 for t in models}, plans=[separate, shared],
                         trials=[trial(group) for group in (False, True, True, False)])


class ServicePair(unittest.TestCase):
    def test_separate_memory_and_performance(self):
        binding, run = fixture()
        self.assertTrue(audit(binding, run)["consistent_speedup"])
        for sample in run["trials"][2]["samples"]:
            sample["responses"]["b"]["steps"][0][2] += 4
        result = audit(binding, run)
        self.assertFalse(result["consistent_speedup"])
        self.assertTrue(result["consistent_memory_saving"])
        self.assertEqual(result["comparisons"][1]["regressions"], ["b.prefill"])

    def test_repeated_manifest_binding(self):
        binding, first = fixture()
        _, second = fixture()
        del first["graphs"]
        self.assertTrue(repeat(binding, first, second)["joined_graphs"])
        first["plans"][0]["b"]["files"]["muxrt_model.json"] = "e"*64
        with self.assertRaises(ValueError):
            repeat(binding, first, second)

    def test_drift(self):
        for field in ("worker", "graph", "ids", "clock", "memory", "order"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                binding, run = fixture()
                trial = run["trials"][1]
                response = trial["samples"][-1]["responses"]["b"]
                if field == "worker":
                    run["plans"][0]["a"]["files"]["worker"] = "e"*64
                elif field == "graph":
                    run["graphs"]["b"] = "a"*64
                elif field == "ids":
                    response["ids"][-1] = 9
                elif field == "clock":
                    response["steps"][0][1] = 1
                elif field == "memory":
                    trial["after_mib"] = [450, 450]
                else:
                    trial["shared"] = False
                audit(binding, run)
