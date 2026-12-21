from copy import deepcopy
import unittest

from axonmill.compilers.select_prefill import screen


def report(rows, first, peak):
    identity = dict.fromkeys(("weights_sha256", "checkpoint_sha256", "config_sha256",
                              "worker_sha256", "graph_without_prefill_rows_sha256"), "a"*64)
    identity["prefill_rows"] = rows
    def run(engine):
        native = engine == "muxrt"
        return dict(engine=engine, runtime=None if native else {"version": "1"},
                    peak_mib=peak if native else 630,
                    samples=[dict(case=1, length=512, ids=[1, int(native)],
                                  first_ms=first, remaining_ms=4)])
    return dict(identity=identity, hardware="gpu", capacity=528, prompts_sha256="b"*64,
                seed=1, generated=2, nvml_poll_ms=10,
                runs=[run(e) for e in ("muxrt", "vllm", "vllm", "muxrt")])


class Selection(unittest.TestCase):
    def test_constraints(self):
        a, b = report(128, 30, 544), report(512, 26, 580)
        for limit, expected in [(550, 128), (630, 512)]:
            result = screen([a, b], 512, 250, limit)
            self.assertEqual(result["trial_prefill_rows"], expected)
            self.assertEqual(result["candidates"][0]["reference_differences"], 1)
        for length, speed, memory in [(16, 1, 600), (512, 251, 630), (512, 250, 543)]:
            with self.assertRaises(ValueError):
                screen([a, b], length, speed, memory)
        with self.assertRaises(ValueError):
            screen([report(512, 26, 631)], 512, 1, 1000)

    def test_changed_inputs_or_outputs(self):
        a, b = report(128, 30, 544), report(512, 26, 580)
        for key in ("hardware", "prompts_sha256", "worker_sha256", "graph_without_prefill_rows_sha256"):
            altered = deepcopy(b)
            (altered if key in b else altered["identity"])[key] = "changed"
            with self.assertRaises(ValueError):
                screen([a, altered], 512, 1, 630)
        relabeled = deepcopy(b)
        for run in relabeled["runs"]:
            run["samples"][0]["case"] = 2
        with self.assertRaises(ValueError):
            screen([a, relabeled], 512, 1, 630)
        for change in ("ids", "first_ms"):
            altered = deepcopy(b)
            for r in altered["runs"][::3]:
                r["samples"][0][change] = [3, 4] if change == "ids" else float("nan")
            with self.assertRaises(ValueError):
                screen([a, altered], 512, 1, 630)

    def test_prefill_requires_matching_clients_and_placement(self):
        a, b = report(64, 4, 544), report(512, 3, 580)
        for field in ("host_sha256", "sdk_sha256", "tokenizer_sha256"):
            with self.assertRaisesRegex(ValueError, "different workloads"):
                screen([a, dict(b, **{field: "1"*64})], 512, 1, 630)
        b["runs"][0]["runtime"] = dict(cpu_placement="compact")
        with self.assertRaisesRegex(ValueError, "native placement"):
            screen([a, b], 512, 1, 630)
        b["runs"][3]["runtime"] = b["runs"][0]["runtime"]
        with self.assertRaisesRegex(ValueError, "different workloads"):
            screen([a, b], 512, 1, 630)

    def test_strict_reference_screen(self):
        data = report(128, 2, 500)
        def select():
            return screen([data], 512, 200, 630, True)["trial_prefill_rows"]
        for run in data["runs"][1:3]:
            run["samples"][0].update(first_ms=3, remaining_ms=6)
        self.assertIsNone(select())
        for run in data["runs"][1:3]:
            run["samples"][0]["ids"] = [1, 1]
        self.assertEqual(select(), 128)
        for field, value in (("first_ms", 2), ("remaining_ms", 4)):
            changed = deepcopy(data)
            for run in changed["runs"][1:3]:
                run["samples"][0][field] = value
            self.assertIsNone(screen([changed], 512, 200, 630, True)["trial_prefill_rows"])
        for run in data["runs"]:
            run["samples"].append(dict(run["samples"][0], case=2, length=16,
                                       ids=[1, int(run["engine"] == "muxrt")]))
        self.assertIsNone(select())
