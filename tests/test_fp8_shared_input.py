"""Bitwise equivalence of original and input-sharing SM120 FP8 projection paths."""

import os
from pathlib import Path
import unittest


@unittest.skipUnless(os.environ.get("AXON_FP8_KERNEL_DIR"), "requires a cached finegrained-fp8 CUDA kernel")
class SharedInputTest(unittest.TestCase):
    def test_full_qwen3_logits_at_prefill_and_verification_widths(self):
        import torch
        from kernels import get_local_kernel
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from transformers.integrations.finegrained_fp8 import FP8Linear
        from transformers.integrations.hub_kernels import _KERNEL_MODULE_MAPPING
        from axonmill.runtime.fp8_shared_input import bind

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("requires SM120")
        from unittest.mock import patch
        ops = get_local_kernel(Path(os.environ["AXON_FP8_KERNEL_DIR"]), "finegrained_fp8")
        with patch.dict(_KERNEL_MODULE_MAPPING, {"finegrained-fp8": ops}), torch.inference_mode():
            cfg = Qwen3Config(hidden_size=512, intermediate_size=1024, num_hidden_layers=2,
                              num_attention_heads=4, num_key_value_heads=2, head_dim=128,
                              vocab_size=1024, attn_implementation="sdpa")
            torch.manual_seed(101)
            model = Qwen3ForCausalLM(cfg).bfloat16().cuda().eval()
            for layer in model.model.layers:
                for group, names in [(layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
                                     (layer.mlp, ("gate_proj", "up_proj", "down_proj"))]:
                    for name in names:
                        old = getattr(group, name)
                        new = FP8Linear(old.in_features, old.out_features, block_size=(128, 128)).cuda()
                        new.weight.copy_((old.weight.float() * 32).to(new.weight.dtype))
                        new.weight_scale_inv = torch.nn.Parameter(
                            torch.full_like(new.weight_scale_inv, 1 / 32, dtype=torch.bfloat16), requires_grad=False)
                        setattr(group, name, new)
            prompts = [torch.randint(0, cfg.vocab_size, (1, width), device="cuda") for width in (1, 7, 8, 33, 64)]
            expected = [model(ids).logits.clone() for ids in prompts]
            self.assertEqual(bind(model)["projections"], 14)
            for ids, reference in zip(prompts, expected, strict=True):
                self.assertTrue(torch.equal(reference, model(ids).logits), str(ids.shape))
            from axonmill.runtime.fp8_packed import bind as pack
            self.assertEqual(pack(model), 2 * cfg.num_hidden_layers)
            for ids, reference in zip(prompts, expected):
                self.assertTrue(torch.equal(reference, model(ids).logits), f"packed {ids.shape}")
