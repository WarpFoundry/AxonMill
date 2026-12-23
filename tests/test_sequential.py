import hashlib
import json
import unittest

from axonmill.compilers.sequential import screen


class SequentialTest(unittest.TestCase):
    def setUp(self):
        self.questions = json.dumps(dict(tokenizer="t", letters={"A": 1},
            rows=[dict(id=i, answer="A") for i in range(3)])).encode()
        self.timing = json.dumps(dict(options=dict(max_tokens=2), samples=[{}],
            local_source_sha256={"tokenizer.json": "t"})).encode()

    def capture(self, tokens=(1, 2, 2)):
        def trace():
            return [dict(ids=[4, 5], token_logprobs=[-1., -2.])]
        return dict(quality_sha=hashlib.sha256(self.questions).hexdigest(),
                    timing_sha=hashlib.sha256(self.timing).hexdigest(),
                    tokenizer="t", before=[0]*3, after=[0]*3, first=trace(), repeat=trace(),
                    rows=[dict(id=i, answer=1, token=t, reverse=t, score=-1., reverse_score=-1.)
                          for i, t in enumerate(tokens)])

    def compare(self, plan, peer=None):
        return screen(self.questions, self.timing, self.capture(), peer or self.capture(), plan)

    def test_identical_still_needs_replay(self):
        result = self.compare(self.capture())
        self.assertEqual(result["status"], "needs_full_replay")
        self.assertEqual(result["trace_positions"], 4)

    def test_inherited_and_new_losses_are_separate(self):
        result = self.compare(self.capture((2, 2, 1)), self.capture((1, 1, 2)))
        self.assertEqual(result["lost_control"], [0])
        self.assertEqual(result["inherited_peer_losses"], [1])
        self.assertEqual(result["peer_losses"], [0, 1])
        self.assertEqual(result["status"], "rejected")

    def test_unchanged_inherited_loss_blocks_promotion(self):
        result = self.compare(self.capture(), self.capture((1, 1, 2)))
        self.assertEqual(result["changed_answers_or_scores"], [])
        self.assertEqual(result["status"], "rejected")

    def test_score_only_drift(self):
        plan = self.capture()
        plan["rows"][1]["reverse_score"] = -3.
        plan["repeat"][0]["token_logprobs"][1] = -4.
        result = self.compare(plan)
        self.assertEqual(result["changed_answers_or_scores"], [1])
        self.assertEqual(result["changed_trace_positions"], 1)
        self.assertEqual(result["status"], "rejected")

    def test_invalid_captures(self):
        for key, value in (("tokenizer", "other"), ("quality_sha", "other"),
                           ("timing_sha", "other"), ("after", [1, 0, 0]),
                           ("first", []), ("rows", [])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.compare(dict(self.capture(), **{key: value}))
        plan = self.capture()
        plan["rows"][1]["reverse"] = 1
        with self.assertRaises(ValueError):
            self.compare(plan)
        plan = self.capture()
        plan["first"][0]["token_logprobs"][0] = float("nan")
        with self.assertRaises(ValueError):
            self.compare(plan)

    def test_history_retains_distinct_answers_even_after_peer_rebuild(self):
        earlier = self.capture((1, 2, 1))
        result = screen(self.questions, self.timing, self.capture(), self.capture((1, 1, 2)),
                        self.capture(), history=[earlier, earlier])
        self.assertEqual(result["peer_losses"], [1])
        self.assertEqual(result["required_losses"], [1, 2])
        self.assertEqual(result["inherited_peer_losses"], [1, 2])
        self.assertEqual(result["prior_captures"], 2)
        result = screen(self.questions, self.timing, self.capture(), self.capture(),
                        self.capture(), history=[earlier])
        self.assertEqual(result["peer_losses"], [])
        self.assertEqual(result["status"], "rejected")
        with self.assertRaises(ValueError):
            screen(self.questions, self.timing, self.capture(), self.capture(),
                   self.capture(), history=[dict(earlier, tokenizer="different")])

    def test_peer_only_score_drift_rejects_unchanged_choices(self):
        peer = self.capture()
        peer["rows"][0]["reverse_score"] = -2.
        peer["repeat"][0]["token_logprobs"][1] = -4.
        result = self.compare(self.capture(), peer)
        self.assertEqual(result["required_losses"], [])
        self.assertEqual(result["score_drift"], {"peer": {"questions": [0], "timing_cases": [0]}})
        self.assertEqual(result["status"], "rejected")

    def test_repeated_case_names_and_invalid_second_case(self):
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from axonmill.compilers.sequential import main

        with TemporaryDirectory() as folder:
            q, t, control, peer = [Path(folder)/name for name in ("q", "t", "control", "peer")]
            q.write_bytes(self.questions)
            t.write_bytes(self.timing)
            control.write_text(json.dumps(self.capture()))
            peer.write_text(json.dumps(self.capture((1, 1, 2))))
            args = ["screen", str(q), str(t), "--case", "one", *([str(control)]*3),
                    "--case", "two", str(control), str(peer), str(control)]
            output = StringIO()
            with patch("sys.argv", args), redirect_stdout(output):
                self.assertEqual(main(), 1)
            reports = json.loads(output.getvalue())
            self.assertEqual(reports["one"]["status"], "needs_full_replay")
            self.assertEqual(reports["two"]["status"], "rejected")
            output = StringIO()
            with patch("sys.argv", args + ["--history", "one", str(peer)]), redirect_stdout(output):
                self.assertEqual(main(), 1)
            reports = json.loads(output.getvalue())
            self.assertEqual(reports["one"]["required_losses"], [1])
            self.assertEqual(reports["two"]["prior_captures"], 0)
            unknown = args + ["--history", "other", str(peer)]
            with patch("sys.argv", unknown), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                main()
            self.assertEqual(error.exception.code, 2)
            for name in ("one", "two"):
                args[-4] = name
                peer.write_text("{}")
                with patch("sys.argv", args), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)
