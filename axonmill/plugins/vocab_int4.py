"""Pack a tied decoder vocabulary projection without changing token embeddings."""

from pathlib import Path
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def pack(weight, group):
    vocab, width = weight.shape
    if weight.dtype != torch.bfloat16 or group not in (32, 64, 128) or width % group:
        raise ValueError(
            "expected BF16 embedding rows divisible by the INT4 group size"
        )
    codes = torch.empty((vocab, width // 2), dtype=torch.uint8)
    scales = torch.empty((vocab, width // group), dtype=torch.float32)
    for begin in range(0, vocab, 2048):
        part = weight[begin : begin + 2048].float().reshape(-1, width // group, group)
        scale = part.abs().amax(-1).clamp_min(1e-12) / 7
        q = (
            (part / scale.unsqueeze(-1)).round().clamp(-7, 7).to(torch.int16) + 8
        ).reshape(-1, width)
        end = begin + len(part)
        codes[begin:end] = (q[:, ::2] | (q[:, 1::2] << 4)).to(torch.uint8)
        scales[begin:end] = scale
    return {"codes": codes, "scales": scales}


def apply(root, stage):
    name, group = stage["source_weight"], stage.get("group", 64)
    for shard in (root / "checkpoint").glob("*.safetensors"):
        with safe_open(shard, framework="pt", device="cpu") as handle:
            if name not in handle.keys():
                continue
            packed = pack(handle.get_tensor(name), group)
        save_file(packed, str(root / "vocab-int4.safetensors"))
        shutil.copyfile(
            Path(__file__).parents[1] / "runtime/vocab_int4.py", root / "vocab_int4.py"
        )
        return [dict(module="vocab_int4", source_weight=name, group=group)]
    raise ValueError(f"missing vocabulary weight {name}")
