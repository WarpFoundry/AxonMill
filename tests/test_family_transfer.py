import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from axonmill.family_transfer import checkpoint_plan, projection_plan, text_plan


class FamilyTransferTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.text = {
            "model_type": "qwen3_5_text",
            "layer_types": ["linear_attention", "full_attention"],
            "num_hidden_layers": 2,
            "hidden_act": "silu",
            "attn_output_gate": True,
            "hidden_size": 128,
            "intermediate_size": 256,
            "head_dim": 64,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "linear_num_key_heads": 1,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 64,
            "linear_value_head_dim": 64,
            "rope_parameters": {"partial_rotary_factor": 0.5},
        }

    def write_config(self, model_type="qwen3_5"):
        (self.root / "config.json").write_text(
            json.dumps({"model_type": model_type, "text_config": self.text})
        )

    def test_different_sizes_and_head_ratios(self):
        for depth, hidden, value_heads in [(12, 512, 1), (36, 2048, 4)]:
            self.text.update(
                num_hidden_layers=depth,
                layer_types=["linear_attention", "full_attention"] * (depth // 2),
                hidden_size=hidden,
                linear_num_value_heads=value_heads,
            )
            self.write_config()
            plan = text_plan(self.root)
            self.assertEqual(plan["hidden"], hidden)
            self.assertEqual(plan["gdn_qkv"], 128 + 64 * value_heads)
            self.assertEqual(
                len(projection_plan(plan)),
                round(depth * 0.75) + round((depth // 2) * 15 / 18),
            )

    def test_rejects_other_types_before_reading_weights(self):
        self.write_config("qwen3_5_moe")
        with self.assertRaisesRegex(ValueError, "model_type"):
            checkpoint_plan(self.root)
        self.text["model_type"] = "qwen3"
        self.write_config()
        with self.assertRaisesRegex(ValueError, "model_type"):
            checkpoint_plan(self.root)

    def test_rejects_incompatible_head_ratio(self):
        self.text.update(linear_num_key_heads=3)
        self.write_config()
        with self.assertRaisesRegex(ValueError, "multiple"):
            text_plan(self.root)

    def test_checks_actual_weight_shape_even_with_matching_model_type(self):
        self.write_config()
        name = "model.language_model.layers.0.mlp.gate_proj.weight"
        header = json.dumps({name: {"dtype": "BF16", "shape": [256, 512]}}).encode()
        (self.root / "model.safetensors").write_bytes(
            len(header).to_bytes(8, "little") + header
        )
        with self.assertRaisesRegex(ValueError, "expected BF16"):
            checkpoint_plan(self.root)
