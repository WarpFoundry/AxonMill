import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


@unittest.skipUnless(importlib.util.find_spec("safetensors"), "requires the model environment")
class DepthArchiveTest(unittest.TestCase):
    def test_renumbers_decoder_weights_and_preserves_linked_source_and_auxiliary(self):
        import torch
        from safetensors.torch import load_file, save_file
        from axonmill.plugins.decoder_depth import apply

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            config = {"model_type": "qwen3_5_text", "num_hidden_layers": 4,
                      "layer_types": ["linear_attention"] * 3 + ["full_attention"]}
            (checkpoint / "config.json").write_text(json.dumps(config))
            prefix = "model.language_model.layers."
            tensors = {f"{prefix}{i}.w": torch.tensor([i]) for i in range(4)}
            tensors["aux.weight"] = torch.tensor([42])
            source = root / "original.safetensors"
            dest = checkpoint / "model.safetensors"
            save_file(tensors, source)
            os.link(source, dest)
            apply(root, {"keep": 2})
            self.assertEqual(set(load_file(source)), set(tensors))
            candidate = load_file(dest)
            self.assertEqual(set(candidate), {prefix + "0.w", prefix + "1.w", "aux.weight"})
            self.assertEqual(candidate[prefix + "1.w"].item(), 3)
            self.assertEqual(candidate["aux.weight"].item(), 42)
            self.assertEqual(json.loads((checkpoint / "config.json").read_text())["num_hidden_layers"], 2)
