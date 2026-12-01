import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from safetensors.torch import save_file

from axonmill.plugins.fp8_feedback import apply
from axonmill.runtime.fp8_feedback import bind
from axonmill.source import digest


class FeedbackTest(unittest.TestCase):
    def test_changes_only_prefill_codes_and_rejects_another_source(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.json"
            source.write_text(json.dumps({"model": "fixture"}))
            name = "proj.weight.codes"
            values = torch.ones((16, 16)).to(torch.float8_e4m3fn)
            parent = root / "fp8.safetensors"
            save_file({name: values}, parent)
            calibration = root / "fit.safetensors"
            fitted = (values.float() * 2).to(values.dtype)
            save_file({name: fitted}, calibration, metadata={"source": digest(source), "parent_fp8": digest(parent)})
            stage = dict(calibration=str(calibration), sha256=digest(calibration))
            binding, = apply(root, stage)
            model = torch.nn.Module()
            model.proj = torch.nn.Module()
            model.proj.register_buffer("w", values.clone())
            model.proj.native_into = lambda x, out: True
            model.proj.register_buffer("decode_weight", values.to(torch.bfloat16))
            address = model.proj.w.data_ptr()
            report = bind(model, root, binding)
            self.assertEqual(report["projections"], 1)
            self.assertEqual(model.proj.w.data_ptr(), address)
            self.assertTrue(torch.equal(model.proj.w.view(torch.uint8), fitted.view(torch.uint8)))
            self.assertTrue(torch.equal(model.proj.decode_weight, torch.ones_like(model.proj.decode_weight)))
            source.write_text(json.dumps({"model": "other"}))
            with self.assertRaisesRegex(ValueError, "another source"):
                apply(root, stage)
