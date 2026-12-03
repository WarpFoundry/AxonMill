"""Check the offline all-row draft artifact against the existing INT8 operator."""

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest


@unittest.skipUnless(importlib.util.find_spec("safetensors"), "requires the optional model worker")
class DraftVocabTest(unittest.TestCase):
    def test_offline_codes_match_runtime_pack_and_leave_target_intact(self):
        import torch
        from safetensors.torch import load_file, save_file
        from axonmill.runtime.int8_decode import Projection
        from evidence.mtp.prepare_draft_vocab import pack

        fake = SimpleNamespace(int8_project=object())
        torch.manual_seed(812)
        target = torch.nn.Linear(8, 5, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            target.weight[0].zero_()
        original = target.weight.detach().clone()
        with TemporaryDirectory() as tmp:
            source, output = (Path(tmp) / n for n in ("src.safetensors", "draft.safetensors"))
            save_file({"head": original}, source)
            pack(source, "head", output)
            tensors = load_file(output)
        baseline = Projection(fake, target, target.weight)
        packed = Projection(fake, target, target.weight, packed=(tensors["codes"], tensors["scales"]))
        self.assertEqual(packed.weight.shape, target.weight.shape)
        torch.testing.assert_close(packed.weight, baseline.weight, atol=0, rtol=0)
        torch.testing.assert_close(packed.scales, baseline.scales, atol=0, rtol=0)
        torch.testing.assert_close(target.weight, original, atol=0, rtol=0)
        with self.assertRaisesRegex(ValueError, "layout"):
            Projection(fake, target, target.weight, packed=(tensors["codes"][:-1], tensors["scales"]))

    def test_int4_group_scales_and_nibble_order(self):
        import torch
        from safetensors.torch import load_file, save_file
        from axonmill.runtime.int8_decode import Projection
        from evidence.mtp.prepare_draft_vocab import pack

        target = torch.nn.Linear(128, 5, bias=False, dtype=torch.bfloat16)
        original = target.weight.detach().clone()
        original[0].zero_()
        with TemporaryDirectory() as tmp:
            src, dst = (Path(tmp) / name for name in ("src.safetensors", "draft.safetensors"))
            save_file({"head": original}, src)
            pack(src, "head", dst, bits=4)
            tensors = load_file(dst)
        codes, scales = tensors["codes"], tensors["scales"]
        fake = SimpleNamespace(int4_project=object())
        projection = Projection(fake, target, original, 4, packed=(codes, scales))
        online = Projection(fake, target, original, 4)
        torch.testing.assert_close(projection.weight, online.weight, atol=0, rtol=0)
        self.assertEqual(scales.shape, (5, 2))
        packed = codes.reshape(5, -1, 4)
        signed = torch.cat([packed & 15, packed >> 4], dim=-1).float().reshape(5, 2, 64) - 8
        error = (signed * scales[..., None] - original.float().reshape_as(signed)).abs()
        self.assertTrue(torch.all(error <= scales[..., None] * 0.50001))
        with self.assertRaisesRegex(ValueError, "layout"):
            Projection(fake, target, original, 4, packed=(codes, scales[:, :1]))
