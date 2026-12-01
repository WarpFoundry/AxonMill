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
