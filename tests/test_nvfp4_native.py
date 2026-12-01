import importlib.util
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("torchao")
    and os.getenv("CUDA_HOME"), "requires the CUDA worker and toolkit",
)
class NativeFP4Test(unittest.TestCase):
    def test_plan_reuse_updates_both_scale_pointers_and_global_scale(self):
        import torch

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("requires SM120")

        from axonmill.plugins.nvfp4_overlay import build_library
        from axonmill.runtime.nvfp4 import NVFP4Linear, pack
        from axonmill.runtime.nvfp4_overlay import Matmul

        with TemporaryDirectory() as temp:
            root = Path(temp)
            build_library(root)
            mm = Matmul(root / "libnvfp4_matmul.so")
            generator = torch.Generator(device="cuda").manual_seed(57)
            for rows, magnitude in ((297, 0.02), (320, 0.001), (297, 2.0)):
                w = torch.randn((512, 256), generator=generator, device="cuda").bfloat16() * magnitude
                x = torch.randn((rows, 256), generator=generator, device="cuda").bfloat16()
                fp = NVFP4Linear(**{k: v.cuda() for k, v in pack(w).items()})
                reference = fp(x).float()
                native = mm(x, fp.codes, fp.blocks, fp.scale.item()).float()
                relative = (native - reference).norm() / reference.norm()
                self.assertLess(relative.item(), 0.006)
            self.assertEqual(len(mm.plans), 2)

    def test_fitted_block_scales_preserve_native_layout_and_improve_weights(self):
        import torch
        from axonmill.compilers.nvfp4_scales import pack_fitted
        from axonmill.runtime.nvfp4 import pack
        from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("requires SM120")
        rng = torch.Generator(device="cuda").manual_seed(101)
        w = torch.randn(192, 320, device="cuda", dtype=torch.bfloat16, generator=rng)
        w[0].zero_()
        w[1, 1] = 23
        errors = []
        for packer in (pack, pack_fitted):
            data = {k: v.cuda() for k, v in packer(w).items()}
            logical = NVFP4Tensor(data["codes"], data["blocks"], 16, torch.bfloat16,
                                  data["scale"], None, is_swizzled_scales=True)
            values = logical.to_dtype(torch.float32)
            errors.append((values - w.float()).square().reshape(-1, 16).sum(-1))
            self.assertEqual(values[0].count_nonzero().item(), 0)
        self.assertTrue(bool((errors[1] <= errors[0] + 1e-5).all()))
        self.assertLess(errors[1].sum().item(), 0.9 * errors[0].sum().item())
