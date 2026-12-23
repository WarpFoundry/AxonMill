import importlib.util
import unittest
from types import SimpleNamespace


@unittest.skipUnless(importlib.util.find_spec("fla"), "requires the FLA CUDA worker")
class FixedGraphTest(unittest.TestCase):
    def test_replay_matches_eager_across_requests_and_grouped_heads(self):
        import torch
        import transformers
        from torch import nn
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5GatedDeltaNet,
            Qwen3_5TextConfig,
        )

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")

        from axonmill.runtime.family_transfer import bind_pair
        from axonmill.runtime.fixed_gdn_graph import bind, supports

        class Cache:
            def __init__(self, conv, state):
                self.layers = [
                    SimpleNamespace(conv_states=conv, recurrent_states=state)
                ]

            def has_previous_state(self, index):
                return True

            def update_recurrent_state(self, state, index):
                self.layers[index].recurrent_states.copy_(state)

        class Projection(nn.Linear):
            def small_into(self, x, out):
                torch.mm(
                    x.reshape(-1, self.in_features),
                    self.weight.T,
                    out=out.view(-1, self.out_features),
                )

        with (
            torch.inference_mode(),
            torch.random.fork_rng(devices=[torch.cuda.current_device()]),
        ):
            torch.manual_seed(917)
            for batch, keys, heads, state_dtype in (
                (1, 2, 2, torch.bfloat16),
                (4, 2, 4, torch.float32),
            ):
                config = Qwen3_5TextConfig(
                    hidden_size=128,
                    linear_num_key_heads=keys,
                    linear_num_value_heads=heads,
                    linear_key_head_dim=64,
                    linear_value_head_dim=64,
                    dtype=torch.bfloat16,
                )
                layer = Qwen3_5GatedDeltaNet(config, 0).to(
                    device="cuda", dtype=torch.bfloat16
                )

                def projection(inputs, outputs):
                    return Projection(
                        inputs, outputs, bias=False, device="cuda", dtype=torch.bfloat16
                    )

                bind_pair(
                    layer,
                    projection(128, layer.conv_dim + layer.value_dim),
                    [layer.conv_dim, layer.value_dim],
                )
                layer.out_proj = projection(layer.value_dim, 128)
                # New Transformers versions dispatch through module-level
                # functions. The legacy graph must refuse these interfaces.
                if transformers.__version__ == "5.25.1":
                    self.assertFalse(hasattr(layer, "causal_conv1d_update"))
                    self.assertFalse(supports(layer))
                    original = layer.forward
                    with self.assertRaisesRegex(ValueError, "incompatible recurrent"):
                        bind(layer, {}, {})
                    self.assertEqual(layer.forward, original)
                    continue
                self.assertTrue(supports(layer))
                eager = layer.forward
                counters = {"gdn_decode_graph": 0}
                scratch = {}
                bind(layer, counters, scratch)
                sessions = []
                for _ in range(2):
                    conv = torch.randn(
                        batch,
                        layer.conv_kernel_size,
                        layer.conv_dim,
                        device="cuda",
                        dtype=torch.bfloat16,
                    ).transpose(1, 2)
                    mem = torch.randn(
                        batch, heads, 64, 64, device="cuda", dtype=state_dtype
                    )
                    sessions.append(
                        (Cache(conv, mem), Cache(conv.clone(), mem.clone()))
                    )
                for index in (0, 1, 0):
                    old, new = sessions[index]
                    x = torch.randn(batch, 1, 128, device="cuda", dtype=torch.bfloat16)
                    expected = eager(x, cache_params=old)
                    actual = layer(x, cache_params=new)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    for field in ("conv_states", "recurrent_states"):
                        torch.testing.assert_close(
                            getattr(old.layers[0], field),
                            getattr(new.layers[0], field),
                            atol=0,
                            rtol=0,
                        )
                self.assertEqual(counters["gdn_decode_graph"], 3)
                self.assertEqual(len(scratch), 1)
