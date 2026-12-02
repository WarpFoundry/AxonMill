"""Package full-vocabulary INT8 proposal weights from a BF16 target tensor."""

import argparse
import json
from pathlib import Path
import shutil

from safetensors import safe_open
from safetensors.torch import save_file
import torch


def pack(source, tensor, output):
    with safe_open(source, framework="pt", device="cpu") as checkpoint:
        if tensor not in checkpoint.keys():
            raise ValueError(f"checkpoint has no tensor {tensor!r}")
        matrix = checkpoint.get_slice(tensor)
        if matrix.get_dtype() != "BF16":
            raise ValueError("expected BF16 vocabulary weights")
        n, k = matrix.get_shape()
        codes = torch.empty((n, k), dtype=torch.int8)
        scales = torch.empty(n, dtype=torch.float32)
        for start in range(0, n, 2048):
            part = matrix[start:start + 2048].float()
            scale = part.abs().amax(1).clamp_min_(1e-12).div_(127)
            codes[start:start + len(part)].copy_(part.div_(scale[:, None]).round_().clamp_(-127, 127))
            scales[start:start + len(part)].copy_(scale)
    save_file({"codes": codes, "scales": scales}, output,
              metadata={"format": "axonmill-mtp-int8-row-v1", "source_tensor": tensor})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("tensor", help="exact target vocabulary parameter name in the indexed checkpoint")
    p.add_argument("library", type=Path, help="AxonMill int8_decode.cu library for the deployed GPU")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    idx = json.loads((a.checkpoint / "model.safetensors.index.json").read_bytes())
    source = a.checkpoint / idx["weight_map"][a.tensor]
    a.output.mkdir(parents=True, exist_ok=True)
    pack(source, a.tensor, a.output / "draft-vocab-int8.safetensors")
    shutil.copyfile(a.library, a.output / "libint8_decode.so")
