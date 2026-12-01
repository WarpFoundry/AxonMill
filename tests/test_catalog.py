import json
from pathlib import Path
import tempfile
import unittest

from axonmill.catalog import DEFAULT, REPLAY, extend, plan, proposals
from axonmill.search import identity


class CatalogTest(unittest.TestCase):
    def make_source(self, folder):
        checkpoint = folder / "checkpoint"
        checkpoint.mkdir()
        (folder / "source.json").write_text(
            json.dumps(dict(hub="example/text", hub_revision="rev"))
        )
        (folder / "architecture.py").write_text("class AlternativeCausalLM: pass\n")
        header = json.dumps(
            {"model.layers.0.mlp.gate_proj.weight": {"dtype": "BF16"}}
        ).encode()
        (checkpoint / "model.safetensors").write_bytes(
            len(header).to_bytes(8, "little") + header
        )

    def test_default_scope_and_explicit_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_source(root)
            target = {"compute_cap": "12.0"}
            active = plan(root, target, DEFAULT)["strategies"]
            replay = plan(root, target, REPLAY)["strategies"]
            self.assertEqual(len(active), 5)
            self.assertTrue(all(len(row["recipe"]) == 1 for row in active.values()))
            for name, row in active.items():
                self.assertEqual(row["recipe_id"], replay[name]["recipe_id"])
            named = plan(root, target, DEFAULT, only=["triton+affine"])["strategies"]
            self.assertEqual(named["triton+affine"]["recipe_id"], replay["triton+affine"]["recipe_id"])
            self.assertEqual(set(plan(root, target, DEFAULT, True)["strategies"]) - set(active), {"prune-16"})

    def test_target_scope_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_source(root)
            old = plan(root, {"compute_cap": "8.0"}, REPLAY)
            new = plan(root, {"compute_cap": "12.0"}, REPLAY)
            self.assertEqual(old["strategies"]["fp8"]["status"], "inapplicable")
            self.assertEqual(new["strategies"]["fp8"]["status"], "pending")
            for name in ("nvfp4-gate", "nvfp4-mlp"):
                self.assertEqual(old["strategies"][name]["status"], "inapplicable")
                self.assertEqual(new["strategies"][name]["status"], "pending")
            self.assertEqual(new["strategies"]["norm"]["status"], "inapplicable")
            self.assertEqual(
                new["strategies"]["qwen35-int8+attention"]["status"], "inapplicable"
            )
            self.assertEqual(
                new["strategies"]["prune-16"]["status"], "disabled_by_policy"
            )
            self.assertEqual(
                new["strategies"]["sgl-nvidia-mega-qwen3.5"]["status"], "reference_only"
            )
            self.assertEqual(old["strategies"].keys(), new["strategies"].keys())
            self.assertEqual(
                new["strategies"]["dense-decode-megakernel"]["status"], "inapplicable"
            )
            info = root / "source.json"
            info.write_text(
                json.dumps(
                    dict(
                        hub="example/text",
                        hub_revision="rev",
                        architecture="Qwen3ForCausalLM",
                    )
                )
            )
            compatible = plan(root, {"compute_cap": "12.0"}, REPLAY)
            self.assertEqual(
                compatible["strategies"]["dense-decode-megakernel"]["status"], "pending"
            )
            recipe = new["strategies"]["triton"]["recipe"]
            self.assertNotIn(
                recipe, proposals([], {identity(recipe)}, {"catalog_plan": old})
            )
            self.assertIn(recipe, proposals([], set(), {"catalog_plan": new}))
            enabled = plan(root, {"compute_cap": "12.0"}, REPLAY, True, ["prune-16"])
            self.assertEqual(
                proposals([], set(), {"catalog_plan": enabled}),
                [enabled["strategies"]["prune-16"]["recipe"]],
            )

    def test_probe_order_preserves_slow_and_unprofiled_candidates(self):
        from axonmill.hardware_profile import family

        spec = json.loads(REPLAY.read_text())
        name = "model.layers.0.mlp.gate_proj.weight"
        self.assertEqual(family([spec["operators"]["nvfp4-gate"]], name), "nvfp4")
        self.assertIsNone(family([spec["operators"]["ao4mixed"]], name))
        plan_rows = {
            key: dict(recipe=[spec["operators"][key]], status="pending", recipe_id=key)
            for key in ("nvfp4-gate", "graphs", "ao4")
        }
        order = ["ao4", "graphs", "nvfp4-gate"]
        settings = dict(
            catalog_plan={"strategies": plan_rows}, hardware_profile={"order": order}
        )
        self.assertEqual(
            proposals([], set(), settings), [plan_rows[n]["recipe"] for n in order]
        )
        self.assertEqual(
            proposals([], {"ao4"}, settings),
            [plan_rows[n]["recipe"] for n in order[1:]],
        )

    def test_historical_recipes_are_still_executable_catalog_entries(self):
        spec = json.loads(REPLAY.read_text())
        history = json.loads(
            (REPLAY.parents[1] / "evidence/catalog-pilots.json").read_text()
        )
        for run in history:
            for name, trial in run["strategies"].items():
                self.assertEqual(
                    identity([spec["operators"][k] for k in spec["strategies"][name]]),
                    trial["recipe_id"],
                )


class ExportTest(unittest.TestCase):
    def test_rejections_and_failed_builds_can_run_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recipe = [dict(plugin="example.transforms:compile", tile=32)]
            key = identity(recipe)
            (root / "trials.json").write_text(
                json.dumps(
                    {
                        key: dict(
                            recipe=recipe,
                            eligible=False,
                            error="unavailable on first GPU",
                        )
                    }
                )
            )
            result = extend(DEFAULT, root)
            parts = result["strategies"]["recipe-" + key]
            self.assertEqual([result["operators"][k] for k in parts], recipe)
            self.assertNotIn("error", result["operators"][parts[0]])
            self.assertIn("projections", result["strategies"])
