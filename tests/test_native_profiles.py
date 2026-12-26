"""Check offline profile construction and fail-closed publication without a GPU."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from axonmill.compilers.native_profiles import expand, main, requests, single_choice, validate_plans


def example():
    target = {"native_worker": "worker", "opening_timing_input": {"generate": "/input_ids"},
              "worker_options": {"mode": "fixed", "muxrt_resident_layouts": [
                  {"id": "small", "extra_mib": 4}, {"id": "full", "extra_mib": 8}]}}
    return ({"model": "text", "abi": 1, "tasks": ["generate"], "targets": {"cuda": target}},
            {"models": [{"device": "gpu", "path": "package"}]})


def resolved():
    return {"devices": {"gpu": 50}, "plans": [
        {"id": name, "profile": name, "model": "text", "compute": ["gpu"],
         "context": 32, "state_spec": "same", "release": {}, "resident_mib": {"gpu": 20},
         "work_mib": {"gpu": 1}, "session_mib": {"gpu": 1},
         "service_timing_budget": {"generate": "/max_new_tokens"}, "options": options}
        for name, options in (("base", {}), ("wide", {"muxrt_resident_layout": "full"}))]}


class NativeProfiles(unittest.TestCase):
    def test_only_existing_offers_are_exposed(self):
        spec, config = example()
        expand(spec, config, [5])
        self.assertEqual([row["profile"] for row in config["models"]], ["base", "cap-5", "wide"])
        opts = [p["worker_options"] for p in spec["targets"]["cuda"]]
        self.assertEqual(opts[0], {"mode": "fixed"})
        self.assertEqual(opts[1]["muxrt_resident_layouts"], opts[2]["muxrt_resident_layouts"][:1])
        self.assertEqual(len(opts[2]["muxrt_resident_layouts"]), 2)
        for caps in ([-1], [0], [2], [8], [5, 6], [5, 5]):
            with self.assertRaises(ValueError):
                expand(*example(), caps)

    def test_decline_incompatible_or_oversized_plans(self):
        profiles = expand(*example(), [])
        validate_plans(resolved(), profiles, "text")
        for change in ({"options": {}}, {"options": {"muxrt_resident_layout": "unknown"}},
                       {"state_spec": "changed"}, {"compute": ["cpu"]}, {"release": {"x": {}}},
                       {"service_timing_budget": {}}, {"resident_mib": {"gpu": 29}}):
            cat = resolved()
            cat["plans"][1].update(change)
            with self.assertRaises(ValueError):
                validate_plans(cat, profiles, "text")

    def test_invalid_prompts(self):
        for prompt in ([], [True], [-1], "1", [1, 2, 3]):
            with self.assertRaises(ValueError):
                list(requests({"samples": [{"prompt": prompt}]}, 4, 2))

    def test_failed_verification_does_not_publish_or_replace_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            panel = root / "panel.json"
            panel.write_text('{"samples":[{"prompt":[1]}]}')
            out = root / "bundle"

            def stage(cmd, **kwargs):
                bundle = cmd[3]
                (bundle / "package").mkdir(parents=True)
                spec, config = example()
                (bundle / "package/muxrt_model.json").write_text(json.dumps(spec))
                (bundle / "deploy.json").write_text(json.dumps(config))

            argv = [str(root), str(out), "--muxrt", str(panel), "--panel", str(panel)]
            with patch("subprocess.run", side_effect=stage), \
                    patch("subprocess.check_output", return_value=json.dumps(resolved())), \
                    patch("axonmill.compilers.native_profiles.probe", side_effect=ValueError("mismatch")), \
                    patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    main(argv)
                self.assertEqual(list(root.iterdir()), [panel])
                out.write_text("original")
                with self.assertRaises(SystemExit):
                    main(argv)
                self.assertEqual(out.read_text(), "original")

    def test_single_requires_matching_ids_and_no_slower_shape(self):
        def rows(name, costs):
            return [dict(input_tokens=i, generated=3, ids_sha256="match",
                         median_ms={name: cost}, work_ms={name: [cost] * 5})
                    for i, cost in enumerate(costs, start=1)]
        runs = {"base": rows("base", [10, 20]), "wide": rows("wide", [4, 21])}
        self.assertEqual(single_choice(runs)[0], "base")
        runs["wide"] = rows("wide", [4, 18])
        self.assertEqual(single_choice(runs)[0], "wide")
        runs["wide"][1]["ids_sha256"] = "other"
        with self.assertRaisesRegex(ValueError, "output mismatch"):
            single_choice(runs)
