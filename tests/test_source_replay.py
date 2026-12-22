import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from axonmill.compilers.graph_trial import main
from axonmill.compilers.reduction_audit import check_choices


class SourceReplayTest(unittest.TestCase):
    def test_order_and_ids(self):
        panel = dict(rows=[dict(id=8, tokens=[2]), dict(id=4, tokens=[3])])
        samples = [dict(id=8, token=2), dict(id=4, token=3)]
        with self.assertRaisesRegex(ValueError, "unaligned"):
            check_choices(panel, dict(samples=samples[::-1]), lambda _: 2)
        result = check_choices(panel, dict(samples=samples), lambda _: 2)
        self.assertEqual(result, dict(total=2, changed=[dict(id=4, expected=3, actual=2)]))

    def test_replay_veto_is_independent_of_accuracy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            digest = "f" * 64
            data = dict(tokenizer=digest, letters={"A": 1, "B": 2},
                        rows=[dict(id=1, tokens=[9], choices=2, answer="A")])
            raw = json.dumps(data)
            (root/"questions").write_text(raw)
            (root/"prompts").write_text(json.dumps(dict(local_source_sha256={"tokenizer.json": digest})))
            panel = dict(panel_sha256=hashlib.sha256(raw.encode()).hexdigest())
            (root/"source").write_text(json.dumps(dict(panel, samples=[dict(id=1, token=1)])))
            (root/"quality.json").write_text(json.dumps(dict(
                panel, peer="18789", mode="quality", greedy_verified=True, text_tokenizer_sha256=digest,
                clamps_before=[0]*3, clamps_after=[0]*3,
                samples=[dict(id=1, answer=1, local=1, peer=1, local_logprob=-1., peer_logprob=-1.)])))
            (root/"plan").mkdir()
            (root/"plan/quality.json").write_text(json.dumps(dict(
                panel, tokenizer=digest, orders=["forward", "reverse"], answers=[dict(id=1, token=1)])))
            argv = ["test", *(str(root/name) for name in ("prompts", "questions", "source", ".", "plan")),
                    "--screen-only", "--verify-source", "trusted.pt2"]
            for drift in (False, True):
                change = [dict(id=1, expected=1, actual=2)] if drift else []
                with patch("sys.argv", argv), patch("sys.stdout", new_callable=io.StringIO) as output, \
                        patch("axonmill.compilers.reduction_audit.verify_source", return_value=dict(changed=change)), \
                        self.assertRaises(SystemExit) as stop:
                    main()
                self.assertEqual(stop.exception.code, int(drift))
                result = json.loads(output.getvalue())
                self.assertEqual(result["ready_for_timing"], [] if drift else ["plan"])
                self.assertEqual(result["retention"]["candidates"]["plan"]["lost"], [])
