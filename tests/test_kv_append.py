import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("transformers"), "requires the model worker")
class KVAppendTest(unittest.TestCase):
    def test_prefix_growth_crop_and_reorder(self):
        import torch
        from transformers.cache_utils import DynamicLayer
        from axonmill.runtime.kv_append import install

        actual, ref, other = (DynamicLayer() for _ in range(3))
        install(actual, 8)
        install(other, 8)
        rng = torch.Generator().manual_seed(19)
        def step(batch, length):
            tensors = [torch.randn((batch, 2, length, d), generator=rng) for d in (8, 4)]
            for got, want in zip(actual.update(*tensors), ref.update(*tensors)):
                torch.testing.assert_close(got, want, rtol=0, atol=0)
            return actual.keys.data_ptr()

        first = step(3, 5)
        self.assertEqual(first, step(3, 3))
        other.update(actual.keys.clone(), actual.values.clone())
        snapshot = other.keys.clone()
        self.assertNotEqual(first, step(3, 1))
        actual.crop(-3)
        ref.crop(-3)
        step(3, 1)
        indices = torch.tensor([2, 0])
        actual.batch_select_indices(indices)
        ref.batch_select_indices(indices)
        step(2, 5)
        torch.testing.assert_close(other.keys, snapshot, rtol=0, atol=0)
