import json
from pathlib import Path
import struct
import tempfile
import unittest

from axonmill.compilers.mixed_layout import bind, read_index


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

    def test_reject_unbound_scale(self):
        with self.assertRaisesRegex(ValueError, "unbound"):
            bind({"orphan.weight_scale": tensor("F32")}, {})


if __name__ == "__main__":
    unittest.main()
