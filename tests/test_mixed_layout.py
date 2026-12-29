import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

from axonmill.compilers.mixed_layout import bind, read_index, shard_digests


def tensor(dtype, *shape):
    return {"shape": list(shape), "dtype": dtype}


class MixedLayout(unittest.TestCase):
    def test_original_offsets_and_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "part.safetensors"
            spec = dict(dtype="U8", shape=[2], data_offsets=[0, 2])
            header = json.dumps({"a": spec}).encode()
            path.write_bytes(struct.pack("<Q", len(header)) + header + b"AB")
            index = root / "model.safetensors.index.json"
            source = dict(metadata={"total_size": 2}, weight_map={"a": path.name})
            index.write_text(json.dumps(source))
            entries, _ = read_index(root)
            self.assertEqual(path.read_bytes()[entries["a"]["offset"]:], b"AB")
            path.write_bytes(path.read_bytes() + b"extra")
            with self.assertRaisesRegex(ValueError, "length"):
                read_index(root)
            source["weight_map"]["a"] = "../part.safetensors"
            index.write_text(json.dumps(source))
            with self.assertRaisesRegex(ValueError, "part"):
                read_index(root)

    def test_expert_scale_is_local(self):
        base = "mlp.experts.7.up_proj"
        rules = {"mlp.experts": dict(quant_algo="W4A16_NVFP4", group_size=16)}
        items = {base+".weight": tensor("U8", 2, 16),
                 base+".weight_scale": tensor("F8_E4M3", 2, 2),
                 base+".weight_scale_2": tensor("F32"),
                 base+".input_scale": tensor("F32")}
        self.assertEqual(bind(items, rules), [])
        weight = items[base+".weight"]
        self.assertEqual(weight["columns"], 32)
        self.assertEqual(weight["global_scale"], base+".weight_scale_2")
        items[base+".weight_scale_2"]["shape"] = [1]
        with self.assertRaisesRegex(ValueError, "scale_2"):
            bind(items, rules)

    def test_shared_lookup_scale_and_mxfp8(self):
        items = {"table.weight_scale_2": tensor("F32", 1),
                 "head.weight": tensor("F8_E4M3", 2, 128),
                 "head.weight_scale": tensor("U8", 2, 4)}
        for i in range(2):
            items[f"table.shard_{i}.weight"] = tensor("U8", 3, 64)
            items[f"table.shard_{i}.weight_scale"] = tensor("F8_E4M3", 3, 8)
        rules = {"table": dict(quant_algo="NVFP4", group_size=16),
                 "head": dict(quant_algo="MXFP8", group_size=32)}
        self.assertEqual(bind(items, rules), [])
        for i in range(2):
            weight = items[f"table.shard_{i}.weight"]
            self.assertEqual(weight["global_scale"], "table.weight_scale_2")
        items["head.weight_scale"]["dtype"] = "F8_E4M3"
        with self.assertRaisesRegex(ValueError, "head.weight_scale"):
            bind(items, rules)

    def test_finite_block_scales_during_digest(self):
        entries = {
            "mx": dict(shard="a", offset=2, bytes=5, dtype="F8_E4M3",
                       encoding="MXFP8", block_scale="exponent"),
            "exponent": dict(shard="b", offset=1, bytes=2, dtype="U8"),
            "packed": dict(shard="b", offset=3, bytes=2, dtype="U8"),
            "nv_scale": dict(shard="b", offset=5, bytes=1, dtype="F8_E4M3"),
        }
        valid = {"a": bytes([255, 127, 0, 1, 126, 128, 254]),
                 "b": bytes([255, 127, 254, 127, 255, 126])}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for key, data in valid.items():
                (root / key).write_bytes(data)
            expected = {k: hashlib.sha256(v).hexdigest() for k, v in valid.items()}
            for size in (1, 3, 7, 16):
                self.assertEqual(shard_digests(root, valid, entries, block=size), expected)
            for key, pos, code, label in (("a", 2, 127, "mx at byte 0"), ("a", 6, 255, "mx at byte 4"),
                                          ("b", 2, 255, "exponent"), ("b", 5, 127, "nv_scale")):
                damaged = bytearray(valid[key])
                damaged[pos] = code
                (root / key).write_bytes(damaged)
                with self.assertRaisesRegex(ValueError, label):
                    shard_digests(root, valid, entries, block=3)
                (root / key).write_bytes(valid[key])
            (root / "a").write_bytes(valid["a"][:-1])
            with self.assertRaisesRegex(ValueError, "truncated"):
                shard_digests(root, valid, entries, block=3)

    def test_reject_unbound_scale(self):
        with self.assertRaisesRegex(ValueError, "unbound"):
            bind({"orphan.weight_scale": tensor("F32")}, {})


if __name__ == "__main__":
    unittest.main()
