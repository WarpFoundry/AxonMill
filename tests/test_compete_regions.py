import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

from axonmill.compilers import compete_regions as competition
from axonmill.compilers.native_regions import sha
from .test_select_regions import fixture


class Competition(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root/"base"
        self.output = self.root/"result"
        self.panels = dict(screen=[1, 2, 3], holdout=[4, 5, 6])
        self.candidates = [(key, key, None) for key in ("wrong", "fast", "slow", "duplicate")]
        self.files(self.base, "original")

    def files(self, folder, name):
        package = folder/"package"
        package.mkdir(parents=True)
        for path in (folder/"deploy.json", folder/"mapping.json", package/"weights.bin", package/"worker"):
            path.write_text("{}" if path.name == "deploy.json" else path.name)
        (package/"muxrt_model.json").write_text(name)
        if name != "original":
            (package/"graph_ops.so").write_text(name)
        return dict(files={p.name: sha(p) for p in package.iterdir()})

    def build(self, host, base, destination, library, *args, **kwargs):
        if library == "wrong":
            raise ValueError("mismatch")
        return self.files(destination, "fast" if library == "duplicate" else library)

    def measure(self, host, folders, panels, repeats):
        row = fixture()
        row["cases"] = {k: list(map(competition.graph_digest, v)) for k, v in panels.items()}
        row["host_sha256"] = sha(host)
        self.assertEqual(list(folders), ["original", "fast", "slow"])
        for name, item in row["artifacts"].items():
            package = folders[name]/"package"
            for key, filename in (("worker", "worker"), ("weights", "weights.bin"),
                                  ("library", "graph_ops.so"), ("manifest", "muxrt_model.json")):
                if (package/filename).exists():
                    item[key+"_sha256"] = sha(package/filename)
        self.round += 1
        row["runs"][0]["warmup_rounds"] += self.round
        return row

    def run_trials(self, outputs):
        self.round = 0
        with (patch.object(competition, "build", self.build),
              patch.object(competition, "replay", side_effect=outputs),
              patch.object(competition.subprocess, "check_output",
                           side_effect=lambda cmd, **kw: str(cmd[5]/"deploy.json"))):
            return competition.compete(self.base/"deploy.json", [self.base], self.candidates,
                                       self.output, self.panels, self.measure, 3, 7)

    def test_unreported_library_blocks_publication(self):
        (self.base/"package/graph_ops_1.so").write_text("stale")
        with self.assertRaisesRegex(ValueError, "artifact library"):
            self.run_trials(["a", "a"])
        self.assertFalse(self.output.exists())

    def test_only_confirmed_winner_remains(self):
        result = self.run_trials(["a", "a"])
        self.assertEqual(result, dict(selected="fast", rejected=dict(wrong="mismatch", duplicate="duplicate of fast")))
        self.assertEqual((self.output/"package/graph_ops.so").read_text(), "fast")
        self.assertEqual(set(self.root.iterdir()), {self.base, self.output})
        evidence = self.output/"competition"
        policy = json.loads((evidence/"policy.json").read_text())
        self.assertEqual(policy["repeat_sha256"], [sha(evidence/"run-1.json")])
        with self.assertRaises(FileExistsError):
            self.run_trials([])

    def test_native_control_keeps_its_library_on_fallback(self):
        (self.base/"package/graph_ops.so").write_text("shared")
        (self.base/"package/graph_ops_1.so").write_text("extra")
        original_files = self.files
        original_measure = self.measure

        def files(folder, name):
            original_files(folder, name)
            package = folder/"package"
            (package/"graph_ops.so").write_text("shared")
            (package/"graph_ops_1.so").write_text("extra")
            return dict(files={p.name: sha(p) for p in package.iterdir()})

        def measure(*args):
            row = original_measure(*args)
            for item in row["artifacts"].values():
                item["extra_library_sha256"] = [sha(self.base/"package/graph_ops_1.so")]
            for run in row["runs"]:
                if run["name"] != "original":
                    run["peak_bytes"] += 1
            return row

        self.files = files
        self.measure = measure
        result = self.run_trials(["same", "same"])
        self.assertEqual(result["selected"], "original")
        self.assertEqual((self.output/"package/graph_ops.so").read_text(), "shared")
        self.assertEqual((self.output/"package/graph_ops_1.so").read_text(), "extra")

    def test_failed_confirmation_is_never_published(self):
        with self.assertRaisesRegex(ValueError, "differs from control"):
            self.run_trials(["a", "b"])
        self.assertEqual(list(self.root.iterdir()), [self.base])

    def test_no_survivor_and_nested_outputs(self):
        self.candidates = self.candidates[:1]
        with self.assertRaisesRegex(ValueError, "no qualified"):
            self.run_trials([])
        self.output = self.base/"nested"
        with self.assertRaisesRegex(ValueError, "outside input"):
            self.run_trials([])
