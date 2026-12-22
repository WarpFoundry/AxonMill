"""Real pipe and process lifetime checks for the installed graph measurement path."""
import sys
from unittest import TestCase
from unittest.mock import patch

from .measure import check_cases, check_outputs
from .wire import channel, receive


def child(source):
    return [sys.executable, "-I", "-S", "-B", "-c", "import os,sys,time\n"+source]


class WireTests(TestCase):
    def test_first_token_panel_uses_independent_requests(self):
        cases = [dict(token_ids=[2]), dict(token_ids=[4])]
        hashes = check_cases(cases, [])
        for invalid in ([], [cases[0]]*2, [dict(token_ids=[True])],
                        [dict(token_ids=[1], max_new_tokens=1)]):
            with self.assertRaises(ValueError):
                check_cases(invalid, [])
        with self.assertRaises(ValueError):
            check_cases(cases, hashes[:1])
        script = """import json
for line in sys.stdin:
    case = json.loads(line)["input"]
    assert case["max_new_tokens"] == 1
    print(json.dumps({"ok":{"token_ids":case["token_ids"]}}), flush=True)
"""
        with channel(child(script)) as proc:
            self.assertEqual(check_outputs(proc, cases), [[2], [4]])

    def test_check_continuation_and_prompt_independence(self):
        case = dict(token_ids=[3, 5], check_steps=3)
        bare = dict(token_ids=[3, 5])
        hashes = check_cases([bare], [])
        self.assertEqual(check_cases([case], []), [dict(prompt=hashes[0], steps=3)])
        with self.assertRaises(ValueError):
            check_cases([case, bare], [])
        with self.assertRaises(ValueError):
            check_cases([case], hashes)
        script = """import json
assert json.loads(input())["input"] == dict(token_ids=[3,5],max_new_tokens=1,more_generation=True)
print(json.dumps(dict(partial=dict(position=2,token_ids=[7]))),flush=True)
assert json.loads(input()) == dict(sequence=0,end=True,data=dict(max_new_tokens=2))
print(json.dumps(dict(ok=dict(token_ids=[7,8,9]))),flush=True)
"""
        with channel(child(script)) as proc:
            self.assertEqual(check_outputs(proc, [case]), [[7, 8, 9]])
        for result in ("[7,8]", "[6,8,9]", "[7,8,True]"):
            with self.assertRaisesRegex(ValueError, "independent check"):
                with channel(child(script.replace("[7,8,9]", result))) as proc:
                    check_outputs(proc, [case])

    def test_large_and_coalesced_replies(self):
        with channel(child('print(2); print("["+" "*150000+"3]"); print(4)')) as proc:
            rows = [receive(proc) for _ in range(3)]
        self.assertEqual([row for row, _ in rows], [2, [3], 4])
        times = [t for _, t in rows]
        self.assertEqual(times, sorted(times))
        self.assertEqual(proc.returncode, 0)

    def test_partial_line_does_not_reset_deadline(self):
        with self.assertRaisesRegex(TimeoutError, "engine response"):
            with channel(child("os.write(1,b'[');time.sleep(10)")) as proc:
                with patch("builders.graph.wire.monotonic", side_effect=[0, 0, 2]):
                    receive(proc, 1)
        self.assertIsNotNone(proc.returncode)

    def test_missing_newline_and_failed_shutdown(self):
        for source, reason in (("os.write(1,b'1')", "complete reply"),
                               ("print(1);sys.exit(7)", "status 7"),
                               ("os.write(1,b'1\\n2\\n')", "trailing"),
                               ("print(1,flush=True);sys.stdin.read();print(2)", "trailing")):
            with self.subTest(source=source), self.assertRaisesRegex(RuntimeError, reason):
                with channel(child(source)) as proc:
                    receive(proc)
            self.assertIsNotNone(proc.returncode)

    def test_failure_keeps_original_exception(self):
        with self.assertRaisesRegex(ValueError, "invalid answer"):
            with channel(child("time.sleep(10)")) as proc:
                raise ValueError("invalid answer")
        self.assertIsNotNone(proc.returncode)

    def test_bounded_shutdown(self):
        with self.assertRaises(TimeoutError):
            with channel(child("print(1,flush=True);time.sleep(10)"), shutdown=.05) as proc:
                receive(proc)
        self.assertIsNotNone(proc.returncode)
