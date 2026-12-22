import hashlib
import json
import unittest

from axonmill.compilers.reference_gaps import compare


class ReferenceGaps(unittest.TestCase):
    def setUp(self):
        self.panel = json.dumps(dict(letters=dict(B=1), rows=[dict(id=7, answer="B", tokens=[4])])).encode()
        digest = hashlib.sha256(self.panel).hexdigest()
        self.test = dict(panel_sha256=digest, mode="quality", samples=[dict(id=7, peer=1, local=0, answer=1)])
        self.original = dict(panel_sha256=digest, samples=[dict(id=7, token=0)])

    def test_gap_and_tie(self):
        import torch
        for lead in (0., 2.):
            rows = compare(self.panel, self.test, self.original, lambda ids: torch.tensor([lead, 0.]))
            self.assertEqual(rows[0]["gap"], lead)
            self.assertEqual(rows[0]["higher"], int(lead > 0))
        with self.assertRaisesRegex(ValueError, "source prediction changed"):
            compare(self.panel, self.test, self.original, lambda ids: torch.tensor([0., 1.]))

    def test_panel_binding(self):
        with self.assertRaisesRegex(ValueError, "different quality panel"):
            compare(self.panel + b" ", self.test, self.original, None)
        self.original["samples"][0]["id"] = 9
        with self.assertRaisesRegex(ValueError, "question order"):
            compare(self.panel, self.test, self.original, None)
