import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from safetensors.torch import save_file

from axonmill.runtime.head_alignment import bind


class OutputAlignmentTest(unittest.TestCase):
    @torch.inference_mode()
    def test_dense_and_single_row_calls_preserve_original_head_and_embedding(self):
        rng = torch.Generator().manual_seed(883)
        head = torch.nn.Linear(32, 16, bias=False).bfloat16()
        tied = torch.nn.Embedding(16, 32)
        tied.weight = head.weight
        snapshot = tied.weight.clone()
        down = torch.randn(32, 8, generator=rng) * .05
        up = torch.randn(8, 32, generator=rng) * .05
        model = SimpleNamespace(get_output_embeddings=lambda: head)
        parent = dict(stages=[dict(plugin="weights")], bindings=[dict(module="fp8")])
        fingerprint = hashlib.sha256(json.dumps(parent, indent=2).encode()).hexdigest()
        stage = dict(module="head_alignment", parent_recipe=fingerprint)
        combined = dict(stages=[*parent["stages"],dict(plugin="head_alignment")],
                        bindings=[*parent["bindings"],stage])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"recipe.json").write_text(json.dumps(combined))
            save_file(dict(up=up,down=down), root/"head_alignment.safetensors")
            original = head.forward
            observed = []
            def record(x):
                observed.append(x)
                return original(x)
            head.forward = record
            bind(model, root, stage)
            for shape in ((1,1,32), (4,1,32), (65,32)):
                x = torch.randn(shape,generator=rng).bfloat16()
                expected = (x.float()+x.float()@down@up).bfloat16()
                torch.testing.assert_close(head(x), original(expected), rtol=0, atol=0)
                torch.testing.assert_close(observed[-1], expected, rtol=0, atol=0)
            torch.testing.assert_close(tied.weight, snapshot, rtol=0, atol=0)
            combined["stages"][0]["plugin"] = "other"
            (root/"recipe.json").write_text(json.dumps(combined))
            with self.assertRaisesRegex(ValueError, "preceding inference recipe"):
                bind(model, root, stage)
