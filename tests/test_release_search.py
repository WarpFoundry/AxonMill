import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from axonmill.qualification import qualify_candidates
from axonmill.search import identity


class ReleaseSearchTest(unittest.TestCase):
    def test_rejection_can_promote_another_measured_package(self):
        first = [{"plugin": "first"}]
        second = [{"plugin": "second"}]
        skipped = [{"plugin": "outside-quality-budget"}]
        trials = {
            identity(r): dict(
                recipe=r, eligible=(r != skipped), metrics={"objective": 2}
            )
            for r in [first, second, skipped]
        }
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "trials.json").write_text(json.dumps(trials))
            bank = work / "bank"

            def assess(result, settings, case, files, recipe, confirmed, output):
                self.assertEqual(files["flat"], bank / "flat.jsonl")
                self.assertTrue(confirmed)
                return dict(
                    qualified=recipe == second,
                    release_recipe=recipe if recipe == second else [],
                )

            with (
                patch(
                    "axonmill.qualification.measure_throughput",
                    side_effect=[
                        dict(complete=False, rates={}),
                        dict(
                            complete=True,
                            rates={"prefill": 1.1, "decode": 1.1},
                            worst_shape_speedup=1.02,
                        ),
                    ],
                ),
                patch("axonmill.qualification.run_quality") as score,
                patch("axonmill.qualification.confirm_alternative", return_value=True),
                patch("axonmill.qualification.assess_recipe", side_effect=assess),
                patch(
                    "axonmill.qualification.write_release",
                    side_effect=lambda pack, out, bank, receipt: (pack, receipt),
                ),
            ):
                pack, receipt = qualify_candidates(
                    work,
                    work / "release",
                    bank,
                    {"settings": {}},
                    {"search_winner": first, "qualified": True, "policy": {}},
                )
            self.assertEqual(pack, work / "packages" / identity(second))
            self.assertEqual(
                [a["status"] for a in receipt["qualification_attempts"]],
                ["rejected_at_throughput", "qualified"],
            )
            self.assertEqual(
                [call.args[-1] for call in score.call_args_list],
                [
                    bank / "alternatives" / identity(second) / "quality-results",
                ],
            )
