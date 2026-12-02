import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from axonmill.controller import measure_candidate
from axonmill.campaign import run_quality


class MeasurementReuseTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.package = self.root / "model"
        self.package.mkdir()
        (self.package / "muxrt_model.json").write_text('{"files":["weights"]}')
        self.weights = self.package / "weights"
        self.weights.write_bytes(b"first")
        self.exp = {
            "settings": {},
            "environment": {},
            "panels": {"search": {"speed_sets": ["short"], "batches": [1]}},
            "panel_hashes": {"search": {}},
        }

    def test_speed_refreshes_after_content_changes_and_requires_all_cases(self):
        datasets = {
            "short": {
                "metrics": [
                    {"batch_size": 1, "prefill_speedup": 1.0, "decode_speedup": 1.0}
                ]
            }
        }

        def evaluate(settings, base, candidate, panel, directory):
            (directory / "evaluation").mkdir(parents=True)
            (directory / "instances.json").write_text("{}")
            (directory / "evaluation/report.json").write_text(
                json.dumps(
                    {
                        "tasks": {
                            "speed": datasets,
                            "quality": {
                                "quality": {
                                    "metrics": {
                                        "mean_kl": 0.0,
                                        "max_kl": 0.0,
                                        "p95_kl": 0.0,
                                    }
                                }
                            },
                        }
                    }
                )
            )

        args = self.root, self.exp, self.package, self.package, "test", "search", None
        with patch("axonmill.controller.evaluate", side_effect=evaluate) as dispatch:
            measure_candidate(*args)
            measure_candidate(*args)
            self.assertEqual(dispatch.call_count, 1)
            self.weights.write_bytes(b"other")
            measure_candidate(*args)
            self.assertEqual(dispatch.call_count, 2)
            self.exp["panels"]["search"]["batches"].append(4)
            with self.assertRaisesRegex(ValueError, "dataset/batch"):
                measure_candidate(*args)

    def test_speed_first_skips_only_ineligible_search_candidates(self):
        from axonmill.search import accepts

        policy = {"screen_speed_first": True, "shape_floor": 1.0, "min_speedup": 1.1}
        self.exp["settings"]["policy"] = policy
        self.exp["panels"]["confirm"] = self.exp["panels"]["search"]
        self.exp["panel_hashes"]["confirm"] = {}
        speed = {"batch_size": 1, "decode_speedup": 1.2, "prefill_speedup": 0.9}

        def evaluate(settings, base, candidate, panel, directory):
            (directory / "evaluation").mkdir(parents=True)
            (directory / "instances.json").write_text("{}")
            (directory / "evaluation/report.json").write_text(json.dumps(
                {"tasks": {"speed": {"short": {"metrics": [speed]}}}}))

        fidelity = dict(mean_kl=0.0, max_kl=0.0, p95_kl=0.0)
        def trial(name, phase):
            return measure_candidate(self.root, self.exp, self.package, self.package, name, phase,
                                     {"search": {}, "confirm": {}})

        with patch("axonmill.controller.evaluate", side_effect=evaluate), patch(
            "axonmill.fidelity.evaluate_panel", return_value=fidelity
        ) as score:
            rejected = trial("slow", "search")
            self.assertNotIn("mean_kl", rejected)
            self.assertFalse(accepts(rejected, {}, policy))
            score.assert_not_called()
            trial("self", "search")
            trial("slow", "confirm")
            speed["prefill_speedup"] = 1.2
            passed = trial("fast", "search")
            self.assertTrue(accepts(passed, {}, policy))
            self.assertEqual(score.call_count, 3)

    def test_quality_rejects_stale_observations_with_an_unchanged_manifest(self):
        args = self.exp, self.package, self.package, {}, self.root / "quality"
        with patch("axonmill.campaign.paired_quality", return_value=set()) as dispatch:
            run_quality(*args)
            self.weights.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                run_quality(*args)
            self.assertEqual(dispatch.call_count, 1)
