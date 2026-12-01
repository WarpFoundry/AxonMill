import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from axonmill.plugins.gdn_graph import apply


class DeltaGraphTest(unittest.TestCase):
    def test_rejects_different_computation_with_the_same_layer_name(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "architecture.py").write_text(
                "class Qwen3_5GatedDeltaNet:\n    def forward(self, x):\n        return 2 * x\n"
            )
            with self.assertRaisesRegex(ValueError, "no verified DeltaNet forward"):
                apply(root, {"batches": [1, 4]})

    def test_eager_path_for_unmatched_requests(self):
        try:
            import torch
            from axonmill.runtime.gdn_graph import wrap
        except ImportError:
            self.skipTest("worker dependencies are optional")
        layer = SimpleNamespace(layer_idx=0, forward=lambda x, **kwargs: (x, kwargs))
        run = wrap(layer, {1, 4})
        occupied = SimpleNamespace(has_previous_state=lambda _: True)
        cold = SimpleNamespace(has_previous_state=lambda _: False)
        for batch, width, cache, mask in (
            (1, 5, occupied, None), (2, 1, occupied, None),
            (4, 1, None, None), (1, 1, cold, None), (1, 1, occupied, object()),
        ):
            x = torch.zeros(batch, width, 2)
            output, args = run(x, cache_params=cache, attention_mask=mask)
            self.assertIs(output, x)
            self.assertIs(args["cache_params"], cache)
            self.assertIs(args["attention_mask"], mask)
