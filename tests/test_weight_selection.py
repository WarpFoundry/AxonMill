import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


@unittest.skipUnless(
    importlib.util.find_spec("transformers") and importlib.util.find_spec("torch"),
    "requires the model worker environment",
)
class WeightSelectionTest(unittest.TestCase):
    def test_quantization_preserves_unused_checkpoint_heads(self):
        import shutil
        import torch
        import transformers
        from safetensors.torch import load_file, save_file
        from transformers import LlamaConfig
        from transformers.models.llama import modeling_llama
        from axonmill.plugins.weights import apply

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            LlamaConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
            ).save_pretrained(checkpoint)
            shutil.copyfile(modeling_llama.__file__, root / "architecture.py")
            (root / "source.json").write_text(
                json.dumps(
                    dict(
                        module=modeling_llama.__name__,
                        architecture="LlamaForCausalLM",
                        transformers=transformers.__version__,
                    )
                )
            )
            active = "model.layers.0.mlp.gate_proj.weight"
            unused = "auxiliary.layers.0.mlp.gate_proj.weight"
            original = torch.ones(64, 32)
            path = checkpoint / "model.safetensors"
            save_file({active: original, unused: original.clone()}, path)
            (binding,) = apply(root, {"mode": "int8"})
            self.assertEqual(binding["names"], [active])
            self.assertTrue(torch.equal(load_file(path)[unused], original))
