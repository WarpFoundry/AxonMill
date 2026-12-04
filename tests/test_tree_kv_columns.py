"""Verify packed tree-path compaction against ordinary tensor slice copies."""

from types import SimpleNamespace
import unittest

import torch


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TreeColumnsTest(unittest.TestCase):
    def test_noncontiguous_path_preserves_each_layer_and_head(self):
        from axonmill.runtime.tree_kv_columns import ColumnBank

        def layer():
            # Each view has padding between heads and token rows.
            def tensor():
                return torch.randn(1, 3, 22, 32, device="cuda", dtype=torch.bfloat16)[:, :, ::2, :17]
            return SimpleNamespace(keys=tensor(), values=tensor())
        layers = [layer(), layer()]
        tensors = [tensor for slot in layers for tensor in (slot.keys, slot.values)]
        expected = [tensor.clone() for tensor in tensors]
        bank = ColumnBank.from_layers(layers)
        for slot, node in [(1, 3), (2, 5), (3, 8)]:
            bank.copy(1 + slot, 1 + node)
            for tensor in expected:
                tensor[:, :, 1 + slot].copy_(tensor[:, :, 1 + node])
        for tensor, reference in zip(tensors, expected):
            self.assertTrue(torch.equal(tensor, reference))
        layers[1].keys = layers[1].keys[:, :1]
        self.assertIsNone(ColumnBank.from_layers(layers))


if __name__ == "__main__":
    unittest.main()
