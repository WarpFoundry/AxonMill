import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from axonmill.compilers.competition import measurement, measure_installed


class InstalledMeasurement(TestCase):
    @patch("axonmill.compilers.competition.subprocess.check_output")
    def test_installed_modes_keep_panels_and_order(self, run):
        panels = dict(screen=[{"test": 1}], holdout=[{"test": 2}])
        folders = {"original": Path("unplanned input"), "second": Path("alt b"), "first": Path("alt a")}
        temporary = []

        def capture(cmd):
            self.assertEqual(cmd[:6], [str(Path("axonmill-graph").resolve()), "--muxrt", str(Path("muxrt").resolve()), "--measure", "--base", folders["original"]])
            self.assertEqual(cmd[6:14], ["--repeats", "7", "--candidate", "second", folders["second"],
                                       "--candidate", "first", folders["first"]])
            for name, rows in panels.items():
                path = cmd[cmd.index("--"+name)+1]
                temporary.append(path)
                self.assertEqual(json.loads(path.read_bytes()), rows)
            return json.dumps({"flags": cmd[14:-4]}).encode()

        run.side_effect = capture
        self.assertIs(measurement(None), measure_installed)
        for opts, flags in [({}, []), (dict(decoder=True), ["--decoder"]),
                            (dict(scheduler="interactive"), ["--bursts", "interactive"]),
                            (dict(matrix=True, scheduler="round-robin"), ["--matrix-bursts", "round-robin"])]:
            with self.subTest(mode=opts):
                self.assertEqual(measure_installed("muxrt", folders, panels, 7, **opts), dict(flags=flags))
                self.assertFalse(any(path.exists() for path in temporary))
        for opts in [dict(matrix=True), dict(decoder=True, scheduler="interactive")]:
            with self.assertRaises(ValueError):
                measure_installed("muxrt", folders, panels, 7, **opts)
        self.assertEqual(run.call_count, 4)

    def test_explicit_callback(self):
        self.assertIs(measurement("axonmill.compilers.competition:measure_installed"), measure_installed)
