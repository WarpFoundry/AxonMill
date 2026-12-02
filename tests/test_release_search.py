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

    def test_release_uses_full_throughput_order_before_expensive_quality(self):
        # Independent confirmation ranked A, B, C. Full workloads rank B, C, A.
        recipes = [[{"plugin": name}] for name in "abc"]
        keys = [identity(recipe) for recipe in recipes]
        trials = {
            key: dict(recipe=r, eligible=True, metrics={"objective": 4 - i})
            for i, (key, r) in enumerate(zip(keys, recipes))
        }
        confirmations = {
            key: dict(eligible=True, metrics=t["metrics"]) for key, t in trials.items()
        }
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "trials.json").write_text(json.dumps(trials))
            costs = [1.02, 1.12, 1.08]
            speeds = [
                dict(
                    complete=True,
                    rates={"prefill": c + 0.01, "decode": c},
                    worst_shape_speedup=1.01,
                )
                for c in costs
            ]

            def assessment(result, settings, case, files, recipe, confirmed, output):
                passed = recipe != recipes[1]
                return dict(qualified=passed, release_recipe=recipe if passed else [])

            with (
                patch(
                    "axonmill.qualification.measure_throughput", side_effect=speeds
                ) as speed,
                patch("axonmill.qualification.run_quality") as quality,
                patch("axonmill.qualification.confirm_alternative") as rerun,
                patch("axonmill.qualification.assess_recipe", side_effect=assessment),
                patch(
                    "axonmill.qualification.write_release",
                    side_effect=lambda package, output, bank, receipt: (
                        package,
                        receipt,
                    ),
                ),
            ):
                package, receipt = qualify_candidates(
                    work,
                    work / "release",
                    work / "bank",
                    {"settings": {}},
                    dict(
                        search_winner=recipes[0],
                        qualified=True,
                        confirmations=confirmations,
                        policy={},
                    ),
                )
            self.assertEqual(speed.call_count, 3)
            rerun.assert_not_called()
            self.assertEqual(
                [c.args[2].name for c in quality.call_args_list], [keys[1], keys[2]]
            )
            self.assertEqual(
                [r["recipe_id"] for r in receipt["throughput_ranking"]],
                [keys[1], keys[2], keys[0]],
            )
            self.assertEqual(package, work / "packages" / keys[2])
            self.assertEqual(
                [r["status"] for r in receipt["qualification_attempts"]],
                ["throughput_passed", "rejected_at_full_bank", "qualified"],
            )


class PublishReuseTest(unittest.TestCase):
    def test_completed_run_reuses_only_a_complete_matching_release(self):
        from axonmill.qualification import publish

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "packages/base"
            source.mkdir(parents=True)
            (source / "recipe.json").write_text('{"bindings":[]}')
            (source / "weight").write_bytes(b"base")
            (source / "muxrt_model.json").write_text(json.dumps({
                "files": ["recipe.json", "weight"], "targets": {"cuda": {"requires": []}}
            }))
            result = dict(model="reference", qualified=False, search_winner=[],
                          search_stop="catalog_exhausted")
            (root / "experiment.json").write_text('{"settings": {}}')
            (root / "result.json").write_text(json.dumps(result))
            (root / "trials.json").write_text("{}")
            bank, out = root / "full-bank", root / "export"
            receipt = publish(root, out, bank)
            self.assertFalse(receipt["qualified"])
            with patch("axonmill.qualification.qualify_candidates", side_effect=AssertionError("rerun")):
                self.assertEqual(publish(root, out, bank), receipt)
                partial = dict(receipt, package_sha256={})
                (bank / "release.json").write_text(json.dumps(partial))
                with self.assertRaisesRegex(ValueError, "release receipt"):
                    publish(root, out, bank)
                (bank / "release.json").write_text(json.dumps(receipt))
                (out / "weight").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "release receipt"):
                    publish(root, out, bank)
                (root / "result.json").write_text(json.dumps(dict(result, search_stop="incomplete_trials")))
                with self.assertRaisesRegex(AssertionError, "rerun"):
                    publish(root, out, bank)
