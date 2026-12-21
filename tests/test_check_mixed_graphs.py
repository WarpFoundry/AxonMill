from copy import deepcopy
import unittest
import hashlib
import io
from pathlib import Path
import tarfile
import tempfile

from axonmill.compilers.check_mixed_graphs import verify, verify_runtime_archive


def fixture():
    h = "a"*64
    rgb = [c*64 for c in "abcda"]
    ids = [1, 2]
    inputs = dict(token_ids=[1, 8, 15], max_new_tokens=2)
    pairs = [dict(text=dict(output=ids.copy(), turns=[i+2, i+4]),
                  image=dict(output=h, turns=[i+1, i+3, *range(i+5, i+10)])) for i in range(0, 36, 9)]
    mixed = dict(device_sha256=h, hardware="gpu", decoder_manifest_sha256=h, diffusion_manifest_sha256=h, released=True,
                 pairs=pairs, image_input=dict(seed=123, steps=7),
                 workers=[dict(before_mib=20, after_mib=20), dict(before_mib=10, after_mib=9)])
    row = dict(mixed=mixed, source_sha256=h, weights_sha256=h, plan_sha256=h, manifest_sha256=h, worker_sha256=h, outputs=dict(first=ids, repeat=ids.copy()))
    return dict(diffusion=dict(rgb_sha256=rgb, manifests=dict(onnx=h, pt2=h)),
                decoder=dict(matching_artifacts=dict(weights_sha256=True, plan_sha256=True, manifest_sha256=True),
                             inputs=dict(first=inputs, repeat=deepcopy(inputs)),
                             imports=dict(onnx=row, pt2=deepcopy(row))))


class MixedGraphs(unittest.TestCase):
    def test_release(self):
        self.assertEqual(verify(fixture())["pt2"], dict(interleaved_pairs=4, resident_mib=29))

    def test_separate_runtime_archive(self):
        data = fixture()
        data["version"] = "test"
        data["decoder"]["import_host_sha256"] = "c"*64
        rows = [data["decoder"], data["diffusion"]]
        rows.extend(row["mixed"] for row in data["decoder"]["imports"].values())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"runtime.tar.gz"
            with tarfile.open(path, "w:gz") as tar:
                for name, key in (("muxrt", "host_sha256"), ("muxrt-cuda-probe", "probe_sha256")):
                    info = tarfile.TarInfo("muxrt-test-linux-x86_64/bin/"+name)
                    info.mode = 0o755
                    info.size = len(name)
                    tar.addfile(info, io.BytesIO(name.encode()))
                    for row in rows:
                        row[key] = hashlib.sha256(name.encode()).hexdigest()
            data["archives"] = {"muxrt-graph-runtime-test-linux-x86_64.tar.gz":
                                hashlib.sha256(path.read_bytes()).hexdigest()}
            verify(data)
            verify_runtime_archive(data, path)
            standalone = deepcopy(data)
            standalone["archives"]["muxrt-graph-builder-test-linux-x86_64.tar.gz"] = "b"*64
            with self.assertRaisesRegex(ValueError, "graph-only"):
                verify(standalone)
            standalone["decoder"]["import_host_sha256"] = rows[0]["host_sha256"]
            verify_runtime_archive(standalone, path)
            standalone["archives"]["muxrt-test-linux-x86_64.tar.gz"] = "a"*64
            with self.assertRaisesRegex(ValueError, "separate import"):
                verify(standalone)
            for row in rows:
                old = row["host_sha256"]
                row["host_sha256"] = "d"*64
                with self.assertRaisesRegex(ValueError, "mixed runtime"):
                    verify(data)
                row["host_sha256"] = old
            for row in rows:
                row["probe_sha256"] = "e"*64
            with self.assertRaisesRegex(ValueError, "binary digest"):
                verify_runtime_archive(data, path)
            path.write_bytes(b"replaced")
            with self.assertRaisesRegex(ValueError, "archive digest"):
                verify_runtime_archive(data, path)

    def test_corrupt_panel(self):
        for path, value in [
            (("pairs", 0, "text", "turns"), [8, 9]),
            (("pairs", 0, "text", "turns"), [10, 11]),
            (("pairs", 0, "text", "turns"), [True, 4]),
            (("pairs", 0, "text", "output"), [2, 1]),
            (("pairs", 0, "image", "output"), "f"*64),
            (("pairs", 1, "image", "turns"), list(range(1, 8))),
            (("device_sha256",), "f"*64), (("diffusion_manifest_sha256",), "f"*64),
            (("image_input", "steps"), 4), (("workers", 1, "after_mib"), 11),
            (("decoder_manifest_sha256",), "f"*64), (("released",), False), (("pairs",), []),
        ]:
            with self.subTest(path=path, value=value):
                data = fixture()
                item = data["decoder"]["imports"]["pt2"]["mixed"]
                for key in path[:-1]:
                    item = item[key]
                item[path[-1]] = value
                with self.assertRaises(ValueError):
                    verify(data)

    def test_stream_receipts(self):
        data = fixture()
        with self.assertRaisesRegex(ValueError, "stream"):
            verify(data, require_stream=True)
        final = dict(ok=dict(token_ids=[1, 2]))
        replies = [dict(partial=dict(position=3, token_ids=[1])), final,
                   dict(partial=dict(accepted_tokens=1)), final, final]
        for row in data["decoder"]["imports"].values():
            row["stream"] = deepcopy(replies)
        verify(data, require_stream=True)
        for bad in (None, replies[:-1], replies[::-1], [dict(partial=dict(position=3, token_ids=[True])), *replies[1:]],
                    [*replies[:2], dict(partial=dict(accepted_tokens=2)), *replies[3:]]):
            data["decoder"]["imports"]["pt2"]["stream"] = bad
            with self.assertRaisesRegex(ValueError, "stream"):
                verify(data)

    def test_serial_turns(self):
        data = fixture()
        pair = data["decoder"]["imports"]["onnx"]["mixed"]["pairs"][0]
        pair["text"]["turns"] = [1, 2]
        pair["image"]["turns"] = list(range(3, 10))
        with self.assertRaisesRegex(ValueError, "serial"):
            verify(data)

    def test_feedback_requires_distinct_trials_and_deployed_winner(self):
        from axonmill.compilers.check_mixed_graphs import check_trials
        a, b = "a"*64, "b"*64
        names = ("views", "combined")
        choice = dict(version=1, selected="views", total_session_mib=dict(views=54, combined=54),
                      trial_sha256=dict(views=a, combined=b))
        def check(row, plan):
            return check_trials(row, "total_session_mib", names, plan)
        self.assertEqual(check(choice, a), "views")
        for bad in (dict(selected="combined"), dict(total_session_mib=dict(views=55, combined=54)),
                    dict(trial_sha256=dict(views=b, combined=b)), dict(trial_sha256=dict(views=a)),
                    dict(total_session_mib=dict(views=True, combined=54))):
            with self.assertRaises(ValueError):
                check(dict(choice, **bad), a)
        with self.assertRaises(ValueError):
            check(choice, b)
        with self.assertRaises(KeyError):
            verify(fixture(), require_feedback=True)

    def test_feedback_control(self):
        from axonmill.compilers.check_mixed_graphs import compare_control
        a, b = "a"*64, "b"*64
        base = fixture()
        base.update(version="test", archives={"host": a, "builder": b})
        base["diffusion"].update(sources=dict(onnx=a, pt2=b), canonical_plan_sha256=a, planner_sha256=a)
        base["decoder"].update(host_sha256=a, planner_sha256=a)
        final = dict(ok=dict(token_ids=[1, 2]))
        for row in base["decoder"]["imports"].values():
            row.update(weights_sha256=a, source_sha256=b, plan_sha256=a,
                       stream=[dict(partial=dict(position=3, token_ids=[1])), final,
                               dict(partial=dict(accepted_tokens=1)), final, final])
        report = deepcopy(base)
        choices = {}
        for fmt, row in report["decoder"]["imports"].items():
            row.update(plan_sha256=b, choice=dict(version=1, weights_sha256=a, selected="smaller",
                       trial_sha256=dict(original=a, smaller=b), workspace_bytes=dict(original=5, smaller=3)))
            choices[fmt] = dict(version=1, selected="original", trial_sha256=dict(original=a, combined=b),
                                total_session_mib=dict(original=1, combined=2))
        report["diffusion"].update(choices=choices, feedback_sha256=a, strategies_sha256=b, plan_sha256=a)
        self.assertEqual(compare_control(report, base)["onnx"]["decoder"], "smaller")
        external = deepcopy(report)
        base["optimizer_sha256"] = external["optimizer_sha256"] = a
        pipeline = deepcopy(external)
        for section in (pipeline, pipeline["decoder"], pipeline["diffusion"]):
            section["pipeline_sha256"] = [a, b]
        for fmt, row in pipeline["decoder"]["imports"].items():
            row["choice"].update(selected="pipeline", trial_sha256=dict(original=a, pipeline=b),
                                 workspace_bytes=dict(original=5, pipeline=3))
            pipeline["diffusion"]["choices"][fmt].update(
                trial_sha256=dict(original=a, pipeline=b), total_session_mib=dict(original=1, pipeline=2))
        self.assertEqual(compare_control(pipeline, base)["pt2"]["decoder"], "pipeline")
        changed = deepcopy(pipeline)
        changed["decoder"]["pipeline_sha256"].reverse()
        with self.assertRaisesRegex(ValueError, "pipeline"):
            compare_control(changed, base)
        changed = deepcopy(pipeline)
        changed["decoder"]["imports"]["pt2"]["choice"]["workspace_bytes"]["pipeline"] = 6
        with self.assertRaisesRegex(ValueError, "selection"):
            compare_control(changed, base)
        for section in (external, external["decoder"], external["diffusion"]):
            section["strategy_sha256"] = b
        for row in external["decoder"]["imports"].values():
            row["choice"].update(selected="third", trial_sha256={"first": a, "second": "c"*64, "third": b},
                                  workspace_bytes={"first": 5, "second": 2, "third": 3})
        self.assertEqual(compare_control(external, base)["pt2"]["decoder"], "third")
        for key, bad in (("trial_sha256", {"first": a, "second": b, "third": b}),
                         ("trial_sha256", {"first": "d"*64, "second": "c"*64, "third": b}),
                         ("selected", "first"), ("workspace_bytes", {"first": 5, "second": 0, "third": 3})):
            changed = deepcopy(external)
            changed["decoder"]["imports"]["onnx"]["choice"][key] = bad
            with self.assertRaises(ValueError):
                compare_control(changed, base)
        external["diffusion"]["strategy_sha256"] = a
        with self.assertRaisesRegex(ValueError, "mixed external"):
            compare_control(external, base)
        report["optimizer_sha256"] = a
        for path, value in [(("archives", "host"), b), (("diffusion", "canonical_plan_sha256"), b),
                            (("decoder", "imports", "pt2", "source_sha256"), a),
                            (("decoder", "imports", "onnx", "mixed", "workers", 1, "after_mib"), 10)]:
            changed = deepcopy(report)
            control = deepcopy(base)
            item = control if path[0] == "diffusion" else changed
            for key in path[:-1]:
                item = item[key]
            item[path[-1]] = value
            with self.assertRaises(ValueError):
                compare_control(changed, control)
