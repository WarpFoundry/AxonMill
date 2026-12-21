import json
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from axonmill.compilers.compete_decoder import bind_scheduler, compete, confirm, graph_digest


class DecoderCompetition(TestCase):
    def test_invalid_choices(self):
        for choices, scheduler in (([1, 1], None), ([0, 8], None), ([32], None),
                                   ([2, 4], "interactive"), ([1, 9], "round-robin")):
            with self.subTest(choices=choices), self.assertRaisesRegex(ValueError, "distinct"):
                compete(None, [], None, {}, None, 4, 7, choices, scheduler=scheduler)

    @patch("axonmill.compilers.compete_decoder.subprocess.check_output")
    def test_uninterrupted_matches_resume(self, run):
        ids = list(range(17))
        run.return_value = json.dumps(dict(ok=dict(token_ids=ids)))
        args = ("host", Path("target"), [dict(token_ids=[4])], [graph_digest(ids)])
        confirm(*args, scheduler=None)
        self.assertEqual(json.loads(run.call_args.kwargs["input"])["input"],
                         dict(token_ids=[4], max_new_tokens=17))
        for bad in (ids[:-1], ids[::-1], [True]*17):
            run.return_value = json.dumps(dict(ok=dict(token_ids=bad)))
            with self.assertRaises(ValueError):
                confirm(*args, scheduler=None)

    @patch("axonmill.compilers.compete_decoder.subprocess.check_output")
    def test_group_identity_and_order(self, run):
        cases = [dict(prompts=[[1], [2]], generated=2), dict(prompts=[[3], [4]], generated=3)]
        outputs = [[1, 2], [3, 4], [5, 6, 7], [8, 9, 10]]
        rows = [json.dumps(dict(ok=dict(token_ids=x))) for x in outputs]
        expected = [graph_digest({"0": x, "1": y}) for x, y in (outputs[:2], outputs[2:])]
        args = ("host", Path("target"), cases, expected)
        run.return_value = "\n".join(rows)
        confirm(*args, scheduler="round-robin")
        self.assertEqual(run.call_args.kwargs["env"]["MUXRT_POLICY"], "round-robin")
        for bad in (rows[:2][::-1]+rows[2:], rows[1:], rows+rows[:1]):
            run.return_value = "\n".join(bad)
            with self.assertRaises(ValueError):
                confirm(*args, scheduler="round-robin")

    @patch("axonmill.compilers.compete_decoder.publish")
    def test_builder_receives_both_captures_and_control(self, publish):
        calls = []

        def builder(host, base, output, **options):
            output.mkdir(parents=True)
            (output/"deploy.json").write_text('{"models":[]}')
            calls.append((base, options["batch_size"], options["prefill_rows"]))

        bases = [Path("a"), Path("b")]
        compete("host", bases, Path("out"), {}, print, 16, 7, [1, 2],
                scheduler="round-robin", prefill_rows=16, builder=builder)
        args, kwargs = publish.call_args
        with TemporaryDirectory() as tmp:
            groups, rejected = kwargs["qualify"]("host", bases, args[2], [], Path(tmp))
            for group in groups:
                for folder in group.values():
                    deployment = json.loads((folder/"deploy.json").read_bytes())
                    self.assertEqual(deployment, dict(models=[], scheduler="round-robin"))
                    with self.assertRaisesRegex(ValueError, "different scheduler"):
                        bind_scheduler(folder, "interactive")
        self.assertEqual(calls, [(base, width, 16) for base in bases for width in (1, 2)])
        self.assertEqual([list(g) for g in groups], [["original", "width2"]]*2)
        self.assertFalse(rejected)
