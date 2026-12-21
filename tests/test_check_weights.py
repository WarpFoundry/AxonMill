import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from axonmill.compilers.check_weights import checkpoint_tensors, read_extent, verify

try:
    import torch
    from safetensors.torch import save_file
except ImportError:
    torch = None


class BlockComparisonTest(unittest.TestCase):
    def test_exact_boundaries_and_tail(self):
        expected = memoryview(bytes(range(23)))
        for block in (1, 4, 23, 24):
            stream = BytesIO(bytes(expected)+b"tail")
            checksum = hashlib.sha256()
            read_extent(stream, len(expected), "w", checksum, expected=expected, block=block)
            self.assertEqual(checksum.digest(), hashlib.sha256(expected).digest())
            self.assertEqual(stream.read(), b"tail")
        for i in (0, 3, 4, 22):
            data = bytearray(expected)
            data[i] ^= 128
            with self.assertRaisesRegex(ValueError, "parameter mismatch"):
                read_extent(BytesIO(data), len(expected), "w", hashlib.sha256(), expected=expected, block=4)
        with self.assertRaisesRegex(ValueError, "truncated"):
            read_extent(BytesIO(expected[:-1]), len(expected), "w", hashlib.sha256(), expected=expected, block=4)


@unittest.skipIf(torch is None, "requires Torch and safetensors")
class WeightAuditTest(unittest.TestCase):
    def test_index_and_shard_coverage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = root/"model.safetensors.index.json"
            parts = {"a": "one.safetensors", "b": "two.safetensors"}
            for key, name in parts.items():
                save_file({key: torch.ones(1)}, root/name)

            def identity():
                with checkpoint_tensors(root) as (files, digest):
                    self.assertEqual(set(files), set(parts))
                    return digest

            index.write_text(json.dumps(dict(weight_map=parts)))
            first = identity()
            save_file({"b": torch.zeros(1)}, root/parts["b"])
            self.assertNotEqual(first, identity())
            for mapping in ({}, dict(parts, a=parts["b"], b=parts["a"]),
                            dict(parts, a="../one.safetensors"), dict(parts, c=parts["a"])):
                index.write_text(json.dumps(dict(weight_map=mapping)))
                with self.assertRaises(ValueError):
                    identity()
            index.write_text('{"weight_map":{"a":"one.safetensors","a":"two.safetensors"}}')
            with self.assertRaisesRegex(ValueError, "duplicate"):
                identity()
            (root/"model.safetensors").touch()
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                identity()

    def test_parameter_changes_fail_even_with_updated_package_digest(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root/"package"
            package.mkdir()
            (root/"config.json").write_text(json.dumps(dict(tie_word_embeddings=True)))
            table = torch.arange(8).reshape(4, 2).bfloat16()
            save_file({"model.embed_tokens.weight": table}, root/"model.safetensors")
            graph = dict(dtype="bf16", constants={
                "w0": dict(offset=0, shape=[4, 2]), "w1": dict(offset=16, shape=[1, 2]),
                "w2": dict(offset=20, shape=[1, 2])},
                nodes=[dict(op="embedding", args=["w0"]),
                       dict(op="rotary", args=["n0", "w1", "w2"]),
                       dict(op="linear", args=["n1", "w0"])])
            manifest = dict(targets=dict(cuda=dict(worker_options=dict(graph=graph))))
            (package/"muxrt_model.json").write_text(json.dumps(manifest))
            mapping = dict(sources=dict(w0="embed.weight", w1="cos", w2="sin"),
                           graph_sha256=hashlib.sha256(json.dumps(graph, sort_keys=True).encode()).hexdigest())

            def package_table(value):
                data = value.view(torch.uint8).numpy().tobytes()+bytes(8)
                (package/"weights.bin").write_bytes(data)
                mapping["weights_sha256"] = hashlib.sha256(data).hexdigest()
                (root/"mapping.json").write_text(json.dumps(mapping))

            package_table(table)
            self.assertEqual(verify(root, root)["verified_parameters"], 1)
            # Replacing the path cannot substitute bytes between a separate
            # digest pass and parameter comparison.
            target = package/"weights.bin"
            other = package/"replacement"
            other.write_bytes(target.read_bytes())

            def swap_file(*args, **kwargs):
                read_extent(*args, **kwargs)
                if other.exists():
                    other.replace(target)

            with patch("axonmill.compilers.check_weights.read_extent", side_effect=swap_file):
                with self.assertRaisesRegex(ValueError, "changed during audit"):
                    verify(root, root)
            # A derived table has no matching checkpoint tensor but is hashed.
            with (package/"weights.bin").open("r+b") as stream:
                stream.seek(20)
                stream.write(b"x")
            with self.assertRaisesRegex(ValueError, "package identity"):
                verify(root, root)
            package_table(table)
            weights = {"model.embed_tokens.weight": table, "lm_head.weight": table.clone()}
            save_file(weights, root/"model.safetensors")
            self.assertEqual(verify(root, root)["verified_parameters"], 2)
            (root/"model.safetensors").unlink()
            parts = {name: f"part-{i}.safetensors" for i, name in enumerate(weights)}
            for name, part in parts.items():
                save_file({name: weights[name]}, root/part)
            index = root/"model.safetensors.index.json"
            index.write_text(json.dumps(dict(weight_map=parts)))
            self.assertEqual(verify(root, root)["verified_parameters"], 2)
            index.unlink()
            weights["lm_head.weight"][0, 0] = -0.0
            save_file(weights, root/"model.safetensors")
            with self.assertRaisesRegex(ValueError, "tied output"):
                verify(root, root)
            save_file({"model.embed_tokens.weight": table}, root/"model.safetensors")
            mapping["sources"].update(w0="head.weight", w1="cos.half", w2="sin.half")
            package_table(table)
            self.assertEqual(verify(root, root)["derived_tables"], ["cos", "sin"])
            mapping["sources"].update(w1="sin.half", w2="cos.half")
            package_table(table)
            with self.assertRaisesRegex(ValueError, "rotary source"):
                verify(root, root)
            mapping["sources"].update(w1="cos.half", w2="sin.half")
            package_table(table+1)
            with self.assertRaisesRegex(ValueError, "parameter mismatch"):
                verify(root, root)

    def test_independent_readout_preserves_checkpoint_identity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root/"package"
            package.mkdir()
            table = torch.arange(8).reshape(4, 2).bfloat16()
            head = table + 1
            save_file({"model.embed_tokens.weight": table, "lm_head.weight": head}, root/"model.safetensors")
            graph = dict(dtype="bf16", constants={
                "w0": dict(offset=0, shape=[4, 2]), "w1": dict(offset=16, shape=[1, 2]),
                "w2": dict(offset=20, shape=[1, 2]), "w3": dict(offset=24, shape=[4, 2])},
                nodes=[dict(op="embedding", args=["w0"]), dict(op="rotary", args=["n0", "w1", "w2"]),
                       dict(op="linear", args=["n1", "w3"])])
            manifest = dict(targets=dict(cuda=dict(worker_options=dict(graph=graph))))
            (package/"muxrt_model.json").write_text(json.dumps(manifest))
            (root/"config.json").write_text(json.dumps(dict(tie_word_embeddings=False)))
            data = table.view(torch.uint8).numpy().tobytes()+bytes(8)+head.view(torch.uint8).numpy().tobytes()
            (package/"weights.bin").write_bytes(data)
            mapping = dict(sources=dict(w0="checkpoint.model.embed_tokens.weight", w1="cos",
                                        w2="sin", w3="checkpoint.lm_head.weight"),
                           graph_sha256=hashlib.sha256(json.dumps(graph, sort_keys=True).encode()).hexdigest(),
                           weights_sha256=hashlib.sha256(data).hexdigest())
            (root/"mapping.json").write_text(json.dumps(mapping))
            self.assertEqual(verify(root, root)["verified_parameters"], 2)
            (root/"config.json").write_text(json.dumps(dict(tie_word_embeddings=True)))
            with self.assertRaisesRegex(ValueError, "sharing"):
                verify(root, root)
