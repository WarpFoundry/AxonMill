"""Reject invalid source migrations before linking a deployment artifact."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import onnx
import torch

from axonmill.compilers import upgrade_onnx, upgrade_torch
from .check_dynamic_operator import sources
from .check_operator_import import register


class DynamicOperator(TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        sources(cls.root)

    def test_torch_bounds(self):
        dest = self.root/"standard.pt2"
        examples = [torch.load(self.root/str(n)/"x.pt", weights_only=True) for n in (1, 8)]
        for bounds, samples in (([1, 9], examples), ([1, 8], examples[:1]), ([1, 8], [examples[0].float()])):
            with self.assertRaises(ValueError):
                upgrade_torch.upgrade(self.root/"input.pt2", dest, providers=[register],
                                      row_range=bounds, examples=samples)
            self.assertFalse(dest.exists())

    def test_onnx_coverage_and_constraint_conflict(self):
        dest = self.root/"standard.onnx"
        src = self.root/"input.onnx"
        samples = [self.root/str(n) for n in (1, 8)]
        with self.assertRaisesRegex(ValueError, "interior"):
            upgrade_onnx.upgrade(src, dest, providers=[register], row_range=[1, 8], examples=samples)
        model = onnx.load(src)
        model.metadata_props.add(key="muxrt.graph.row_range", value="[1,6]")
        onnx.save(model, self.root/"conflict.onnx")
        with self.assertRaisesRegex(ValueError, "already declares"):
            upgrade_onnx.upgrade(self.root/"conflict.onnx", dest, providers=[register],
                                 row_range=[1, 8], examples=samples+[self.root/"3"])
        self.assertFalse(dest.exists())
