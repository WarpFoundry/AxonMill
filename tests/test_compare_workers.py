from copy import deepcopy
import unittest

from axonmill.compilers.compare_workers import compare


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
