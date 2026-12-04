import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("transformers"), "requires the model worker")
class StaticGainTest(unittest.TestCase):
    def test_cached_fp32_gain_preserves_checkpoint_rounding(self):
        import torch
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm
        from axonmill.runtime.static_gain import bind

        torch.manual_seed(127)
        model = Qwen3_5RMSNorm(256, eps=1e-6).eval().bfloat16()
        with torch.inference_mode():
            model.weight.copy_(torch.randn_like(model.weight))
            inputs = [torch.randn(1, count, 256).bfloat16() for count in (1, 4, 61)]
            expected = [model(x) for x in inputs]
            bind(model)
            self.assertNotIn("_axon_rms_gain", model.state_dict())
            for x, y in zip(inputs, expected):
                self.assertTrue(torch.equal(model(x), y))
