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

    def test_packed_snapshot_output_matches_every_prefix(self):
        import torch
        from types import SimpleNamespace
        from torch import nn
        from axonmill.runtime.speculative_gdn import _snapshot_verify

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        torch.manual_seed(37)
        heads, dim, width = 2, 128, 4
        channels = 3 * heads * dim
        def samples(*shape):
            return torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        layer = SimpleNamespace(head_v_dim=dim, head_k_dim=dim, num_v_heads=heads, num_k_heads=heads,
                                layer_idx=0, _axon_direct_history=False, A_log=samples(heads),
                                dt_bias=samples(heads), conv1d=nn.Conv1d(channels, channels, 4, groups=channels,
                                                                        device="cuda", dtype=torch.bfloat16))
        conv = samples(1, channels, 4)
        initial = samples(1, heads, dim, dim).float()
        cache = SimpleNamespace(_axon_prefix_states={})
        buffers = {}
        with torch.inference_mode():
            for _ in range(2):
                raw, a, b = samples(1, width, channels), samples(1, width, heads), samples(1, width, heads)
                args = (layer, cache, raw, conv, initial, a, b)
                expected, tx = _snapshot_verify(*args, None)
                states = tx[-1].clone()
                output, packed_tx = _snapshot_verify(*args, buffers)
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
                torch.testing.assert_close(packed_tx[0], tx[0], rtol=0, atol=0)
                torch.testing.assert_close(packed_tx[-1], states, rtol=0, atol=0)
                self.assertTrue(buffers["packed"].is_contiguous())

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
