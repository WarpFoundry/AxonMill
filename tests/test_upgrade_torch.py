from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from axonmill.compilers.upgrade_torch import upgrade


class Migration(unittest.TestCase):
    def test_static_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp)/"old.pt2"
            new = Path(tmp)/"new.pt2"
            # Create a historical export in a separate interpreter. The
            # migration must supply its own schemas without custom kernels.
            subprocess.run([sys.executable, "-I", "-c", """
import sys, torch
lib = torch.library.Library("muxrt", "FRAGMENT")
lib.define("group_rms(Tensor x, Tensor weight, float eps) -> Tensor")
lib.impl("group_rms", lambda x, weight, eps: torch.empty_like(x), "Meta")
class Model(torch.nn.Module):
    def forward(self, x, w):
        return torch.ops.muxrt.group_rms.default(x, w, 1e-5)
x = torch.arange(16).reshape(2, 8).bfloat16()
w = torch.arange(4).bfloat16()
torch.export.save(torch.export.export(Model(), (x, w)), sys.argv[1])
""", old], check=True)
            self.assertEqual(upgrade(old, new)["replaced"], {"muxrt.group_rms.default": 1})
            with self.assertRaises(FileExistsError):
                upgrade(old, new)
            with self.assertRaisesRegex(ValueError, "no legacy"):
                upgrade(new, Path(tmp)/"unused.pt2")
            self.assertEqual(set(Path(tmp).iterdir()), {old, new})
            subprocess.run([sys.executable, "-I", "-c", """
import sys, torch
program = torch.export.load(sys.argv[1])
(x, w), _ = program.example_inputs
expected = w * torch.nn.functional.rms_norm(x.reshape(-1, 4), [4], None, 1e-5)
torch.testing.assert_close(program.module()(x, w), expected.reshape_as(x), atol=0, rtol=0)
""", new], check=True)

    def test_explicit_provider_with_reference(self):
        def correct(register):
            register("demo::square", "Tensor x", torch.square, lambda x: x * x)

        def masked(register):
            # Only the call boundary exposes this error. The consumer is ReLU.
            register("demo::square", "Tensor x", torch.square, lambda x: torch.where(x == 0, -1., x*x))

        def incorrect(register):
            register("demo::square", "Tensor x", torch.square, lambda x: x + x)

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/"input.pt2"
            dest = Path(tmp)/"standard.pt2"
            subprocess.run([sys.executable, "-I", "-c", """
import sys, torch
lib = torch.library.Library("demo", "FRAGMENT")
lib.define("square(Tensor x) -> Tensor")
lib.impl("square", lambda x: torch.empty_like(x), "Meta")
class Model(torch.nn.Module):
    def forward(self, x):
        return torch.relu(torch.ops.demo.square.default(x))
x = torch.arange(8).reshape(2, 4).bfloat16()
torch.export.save(torch.export.export(Model(), (x,)), sys.argv[1])
""", source], check=True)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                upgrade(source, dest, providers=[correct, incorrect])
            with self.assertRaises(AssertionError):
                upgrade(source, dest, providers=[incorrect])
            with self.assertRaises(AssertionError):
                upgrade(source, dest, providers=[masked])
            self.assertFalse(dest.exists())
            report = upgrade(source, dest, providers=[correct])
            self.assertEqual(report["replaced"], {"demo.square.default": 1})
            result = torch.export.load(dest)
            self.assertEqual([str(n.target) for n in result.graph.nodes if n.op == "call_function"],
                             ["aten.mul.Tensor", "aten.relu.default"])
