"""The draft pack must preserve every source row and the packed projection order."""

import importlib.util
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("safetensors") and importlib.util.find_spec("torch"),
                     "requires the optional model worker")
class DraftPackTest(unittest.TestCase):
    def test_stack_and_scales(self):
        import torch
        from safetensors import safe_open
        from safetensors.torch import save_file
        from evidence.eagle3.prepare_int8 import quantize

        parts = [torch.tensor([[0, 0, 0, 0], [2, 1, 0, -2]], dtype=torch.bfloat16),
                 torch.tensor([[4, -3, 2, 1]], dtype=torch.bfloat16)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "draft.safetensors"
            save_file({"query": parts[0], "key": parts[1]}, path)
            with safe_open(path, framework="pt") as handle:
                codes, scale = quantize([handle.get_slice("query"), handle.get_slice("key")])
        self.assertEqual(codes.dtype, torch.int8)
        restored = codes.float() * scale[:, None]
        self.assertTrue(torch.all((restored - torch.cat(parts)).abs() <= scale[:, None] * .501))
