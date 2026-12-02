"""Opt-in BF16 vocabulary GEMM with FP32 output for precision diagnostics."""

from types import MethodType

import torch
from torch import nn


def fp32_logits(head, hidden):
    weight = head.weight
    flat = hidden.reshape(-1, weight.shape[1])
    logits = torch.mm(flat, weight.T, out_dtype=torch.float32)
    if head.bias is not None:
        logits.add_(head.bias)
    return logits.reshape(*hidden.shape[:-1], weight.shape[0])


def bind(model):
    """Keep the original BF16 vocabulary weights and activations, including weight tying."""
    head = model.get_output_embeddings()
    if type(head) is not nn.Linear or head.weight.dtype != torch.bfloat16 or "forward" in vars(head):
        raise ValueError("FP32 vocabulary output requires an unmodified BF16 Linear output head")
    if head.weight.device.type != "cuda":
        raise ValueError("FP32 output from a BF16 torch.mm requires a CUDA target")
    head.forward = MethodType(fp32_logits, head)
    return {"operator": "bf16-vocabulary-fp32-output", "vocab_size": head.out_features}
