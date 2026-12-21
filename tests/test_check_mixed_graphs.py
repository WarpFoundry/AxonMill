from copy import deepcopy
import unittest

from axonmill.compilers.check_mixed_graphs import verify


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
    row = dict(mixed=mixed, manifest_sha256=h, worker_sha256=h, outputs=dict(first=ids, repeat=ids.copy()))
    return dict(diffusion=dict(rgb_sha256=rgb, manifests=dict(onnx=h, pt2=h)),
                decoder=dict(inputs=dict(first=inputs, repeat=deepcopy(inputs)),
                             imports=dict(onnx=row, pt2=deepcopy(row))))


class MixedGraphs(unittest.TestCase):
    def test_release(self):
        self.assertEqual(verify(fixture())["pt2"], dict(interleaved_pairs=4, resident_mib=29))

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
