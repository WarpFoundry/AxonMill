"""Load an independent full-vocabulary quantized head for MTP proposals."""

from pathlib import Path

import torch
from safetensors import safe_open

from .int8_decode import Projection, library


def load(target_head, root, bits=8):
    weight = target_head.weight
    if (type(target_head) is not torch.nn.Linear or target_head.bias is not None
            or weight.dtype != torch.bfloat16 or weight.device.type != "cuda"):
        raise ValueError("draft vocabulary requires a plain CUDA BF16 target head")
    root = Path(root)
    if weight.shape[1] % 4 or weight.shape[1] > 65536:
        raise ValueError("unsupported draft vocabulary row width")
    with safe_open(root / f"draft-vocab-int{bits}.safetensors", framework="pt", device=str(weight.device)) as packed:
        if (packed.metadata() or {}).get("format") != f"axonmill-mtp-int{bits}-row-v1":
            raise ValueError("unknown draft vocabulary format")
        codes = packed.get_tensor("codes")
        scales = packed.get_tensor("scales")
    return Projection(library(root / "libint8_decode.so"), target_head, weight, bits, packed=(codes, scales))
