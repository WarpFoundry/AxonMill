import importlib.util
import unittest


@unittest.skipUnless(
    importlib.util.find_spec("triton"), "requires the CUDA worker environment"
)
class PrecisionTest(unittest.TestCase):
    def test_fused_prefill_convolution_writes_contiguous_qkv_at_ragged_lengths(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        from axonmill.runtime.gdn_conv_layout import convolve

        gen = torch.Generator().manual_seed(210)
        width = 79
        weight = torch.randint(-2, 3, (3 * width, 1, 4), generator=gen).bfloat16().cuda()
        for batch, length in ((1, 1), (2, 13), (4, 35)):
            x = torch.randint(-2, 3, (batch, length, 3 * width), generator=gen).bfloat16().cuda()
            x = x.transpose(1, 2)
            y = torch.nn.functional.conv1d(x, weight, padding=3, groups=3 * width)
            expected = torch.nn.functional.silu(y[:, :, :length]).transpose(1, 2).chunk(3, -1)
            for plane, reference in zip(convolve(x, weight), expected):
                self.assertTrue(plane.is_contiguous())
                torch.testing.assert_close(plane, reference, rtol=0.008, atol=0.001)

    def test_small_fp8_rows_use_the_packaged_weight_values(self):
        import torch
        from axonmill.runtime.fp8 import FP8Linear

        codes = (
            torch.arange(-8, 8, dtype=torch.float32)
            .reshape(2, 8)
            .to(torch.float8_e4m3fn)
        )
        scale = torch.tensor([0.37])
        op = FP8Linear(codes, scale, "bf16-cache")
        hidden = torch.ones(4, 1, 8, dtype=torch.bfloat16)
        expected = torch.nn.functional.linear(
            hidden, (codes.float() * scale).bfloat16()
        )
        torch.testing.assert_close(op(hidden), expected, rtol=0, atol=0)

    def test_joint_projection_pack_survives_serialization_and_keeps_both_scales(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import torch
        from safetensors.torch import save_file, load_file
        from axonmill.package import emit

        base = "model.layers.0.mlp."
        gate, up = base + "gate_proj.weight", base + "up_proj.weight"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "source" / "checkpoint"
            checkpoint.mkdir(parents=True)
            data = {
                gate: torch.ones(32, 64, dtype=torch.bfloat16),
                up: torch.full((32, 64), 2.0, dtype=torch.bfloat16),
            }
            save_file(data, checkpoint / "model.safetensors")
            stage = dict(plugin="weights", mode="fp8", fuse_gate_up=True)
            with patch(
                "axonmill.plugins.weights.parameter_names", return_value=set(data)
            ):
                emit(root / "source", root / "candidate", "candidate", [stage])
            pkg = root / "candidate"
            self.assertTrue((pkg / "mlp_contract.py").is_file())
            self.assertTrue(
                json.loads((pkg / "recipe.json").read_text())["bindings"][0][
                    "fuse_gate_up"
                ]
            )
            packed = load_file(pkg / "fp8.safetensors")
            torch.testing.assert_close(packed[gate + ".scale"], packed[up + ".scale"])
            for key in data:
                torch.testing.assert_close(
                    (
                        packed[key + ".codes"].float() * packed[key + ".scale"]
                    ).bfloat16(),
                    data[key],
                )

    def test_packed_head_matches_explicit_dequantization_for_both_paths(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        from axonmill.plugins.vocab_int4 import pack
        from axonmill.runtime.vocab_int4 import VocabHead

        gen = torch.Generator().manual_seed(117)
        weight = torch.randn(73, 192, generator=gen).bfloat16()
        packed = pack(weight, 32)
        codes = packed["codes"]
        pair = torch.stack((codes & 15, codes >> 4), -1).flatten(1)
        dequant = (
            ((pair.float() - 8) * packed["scales"].repeat_interleave(32, -1))
            .bfloat16()
            .cuda()
        )
        op = VocabHead(codes.cuda(), packed["scales"].cuda(), 32)
        for rows in (1, 4, 5, 37):
            x = torch.randn(rows, 192, generator=gen).bfloat16().cuda()
            with self.subTest(rows=rows):
                torch.testing.assert_close(
                    op(x), torch.nn.functional.linear(x, dequant), atol=0.125, rtol=0.01
                )
