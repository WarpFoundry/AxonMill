import json
from pathlib import Path
import unittest

from axonmill.search import DEFAULT_MAX_MEAN_KL, seeded_neighborhood


class ProfileTest(unittest.TestCase):
    def test_default_proposals_use_stock_reference_and_no_pruning(self):
        path = Path(__file__).resolve().parents[1] / "profiles/blackwell-text.json"
        settings = json.loads(path.read_text())
        self.assertEqual(settings["reference_attention"], "auto")
        self.assertEqual(settings["policy"]["max_mean_kl"], DEFAULT_MAX_MEAN_KL)
        seeds = seeded_neighborhood([], set(), settings)
        reachable = seeds + [
            [settings["recipes"][name]] for name in settings["neighbors"]
        ]
        self.assertFalse(
            any(
                stage.get("mode") == "prune" for recipe in reachable for stage in recipe
            )
        )
        self.assertEqual(
            {s["bits"] for r in seeds for s in r if s["plugin"] == "torchao"}, {4, 8}
        )
