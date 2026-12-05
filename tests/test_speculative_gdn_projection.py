"""Verify capture-stable outputs and module hooks for GDN projections."""

import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("triton"), "requires the model worker")
class GdnProjectionTest(unittest.TestCase):
    def test_snapshot_decay_is_private_to_the_loaded_weights(self):
        import torch
        from torch import nn
        from axonmill.runtime.speculative_gdn import _snapshot_verify, prepare_decay

        def body(values):
            layer = nn.Module()
            layer.A_log = nn.Parameter(torch.tensor(values, dtype=torch.bfloat16))
            layer._axon_block_verifier = (_snapshot_verify, None)
            return nn.Sequential(layer)

        first, second = body([0.5, -1.0]), body([1.0, -0.25])
        for model in (first, second):
            prepare_decay(model)
            layer = model[0]
            torch.testing.assert_close(layer._axon_decay, -layer.A_log.float().exp(), rtol=0, atol=0)
            self.assertEqual(set(model.state_dict()), {"0.A_log"})
            self.assertFalse(layer._axon_decay.requires_grad)
        self.assertNotEqual(first[0]._axon_decay.data_ptr(), second[0]._axon_decay.data_ptr())
        with self.assertRaisesRegex(ValueError, "snapshot verification"):
            prepare_decay(nn.Identity())

    def test_reuse_and_hook_fallback(self):
        import torch
        from torch import nn
        from axonmill.runtime.speculative_gdn import _projection

        with torch.inference_mode():
            linear = nn.Linear(32, 24, bias=False, dtype=torch.bfloat16)
            x = torch.randn(2, 3, 32, dtype=torch.bfloat16)
            buffers = {}
            first = _projection(linear, x, buffers, "qkv", True)
            torch.testing.assert_close(first, linear(x), rtol=0, atol=0)
            y = torch.randn_like(x)
            again = _projection(linear, y, buffers, "qkv", True)
            self.assertIs(first, again)
            torch.testing.assert_close(again, linear(y), rtol=0, atol=0)
            hook = linear.register_forward_hook(lambda _layer, _args, output: output + 1)
            try:
                hooked = _projection(linear, y, buffers, "qkv", True)
                self.assertIs(first, hooked)
                torch.testing.assert_close(hooked, linear(y), rtol=0, atol=0)
            finally:
                hook.remove()


if __name__ == "__main__":
    unittest.main()
