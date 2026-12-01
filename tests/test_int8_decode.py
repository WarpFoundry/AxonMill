import importlib.util
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest


@unittest.skipUnless(
    importlib.util.find_spec("torch") and os.environ.get("CUDA_HOME"),
    "requires CUDA toolkit and worker",
)
class Int8ProjectionTest(unittest.TestCase):
    def test_projection_uses_signed_dot_products_and_row_scales(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        from axonmill.plugins.int8_decode import apply
        from axonmill.runtime.int8_decode import library, Projection

        with TemporaryDirectory() as temp:
            root = Path(temp)
            apply(root, {})
            gen = torch.Generator().manual_seed(31)
            w = torch.randn(73, 128, generator=gen).bfloat16()
            w[0].zero_()
            op = Projection(
                library(root / "libint8_decode.so"),
                SimpleNamespace(forward=lambda x: x),
                w.cuda(),
            )
            # Torch CUDA lowers division by a Python scalar to multiplication
            # by its FP32 reciprocal. Match the packed weight convention at ties.
            ws = w.float().abs().amax(-1).clamp_min(1e-12) * (1.0 / 127)
            wq = (w.float() / ws[:, None]).round().clamp(-127, 127).int()
            for n in (1, 4):
                x = torch.randn(n, 128, generator=gen).bfloat16()
                x[0, ::2] = 0
                xs = x.float().abs().amax(-1).clamp_min(1e-12) / 127
                xq = (x.float() / xs[:, None]).round().clamp(-127, 127).int()
                expected = ((xq @ wq.T).float() * ws[None, :] * xs[:, None]).bfloat16()
                torch.testing.assert_close(op(x.cuda()).cpu(), expected, rtol=0, atol=0)
            four = Projection(
                library(root / "libint8_decode.so"),
                SimpleNamespace(forward=lambda x: x),
                w.cuda(),
                bits=4,
            )
            groups = w.float().reshape(len(w), 2, 64)
            scale4 = groups.abs().amax(-1).clamp_min(1e-12) * (1.0 / 7)
            q4 = (groups / scale4[:, :, None]).round().clamp(-7, 7).int()
            for n in (1, 4):
                x = torch.randn(n, 128, generator=gen).bfloat16()
                xs = x.float().abs().amax(-1).clamp_min(1e-12) / 127
                xq = (x.float() / xs[:, None]).round().int().reshape(n, 2, 64)
                terms = [
                    (xq[:, g] @ q4[:, g].T).float() * scale4[:, g] for g in range(2)
                ]
                expected = ((terms[0] + terms[1]) * xs[:, None]).bfloat16()
                torch.testing.assert_close(
                    four(x.cuda()).cpu(), expected, rtol=0.008, atol=0.001
                )
            x = torch.ones(2, 128, device="cuda", dtype=torch.bfloat16)
            self.assertIs(op(x), x)
