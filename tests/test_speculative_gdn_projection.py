"""Verify capture-stable outputs and module hooks for GDN projections."""

import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("triton"), "requires the model worker")
class GdnProjectionTest(unittest.TestCase):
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
