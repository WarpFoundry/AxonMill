"""Build row-scaled proposal weights from a published single-layer EAGLE3 checkpoint."""

import argparse
from hashlib import file_digest
from pathlib import Path
import shutil
import sys

from safetensors import safe_open
from safetensors.torch import save_file
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from axonmill.runtime.eagle3_int8 import GROUPS


def quantize(parts):
    rows = sum(matrix.get_shape()[0] for matrix in parts)
    cols = parts[0].get_shape()[1]
    codes = torch.empty((rows, cols), dtype=torch.int8)
    scales = torch.empty(rows, dtype=torch.float32)
    offset = 0
    for matrix in parts:
        n, k = matrix.get_shape()
        if matrix.get_dtype() != "BF16" or k != cols:
            raise ValueError("expected BF16 matrices with a common input width")
        for start in range(0, n, 512):
            block = matrix[start:start + 512].float()
            scale = block.abs().amax(1).clamp_min_(1e-12).div_(127)
            sl = slice(offset + start, offset + start + len(block))
            codes[sl].copy_(block.div_(scale[:, None]).round_().clamp_(-127, 127))
            scales[sl].copy_(scale)
        offset += n
    return codes, scales


def prepare(source, library, output, arch):
    output.mkdir()
    tensors = {}
    with safe_open(source, framework="pt", device="cpu") as handle:
        for dest, sources in GROUPS.items():
            codes, scales = quantize([handle.get_slice(s + ".weight") for s in sources])
            tensors[dest + ".codes"] = codes
            tensors[dest + ".scales"] = scales
    with source.open("rb") as raw:
        sha = file_digest(raw, "sha256").hexdigest()
    save_file(tensors, output / "eagle3-int8.safetensors",
              metadata={"format": "eagle3-w8a8-v1", "architecture": arch, "source_sha256": sha})
    shutil.copy(library, output / "libint8_decode.so")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "library", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--architecture", required=True, help="CUDA ISA of the supplied native library, e.g. sm_120")
    args = p.parse_args()
    prepare(args.checkpoint, args.library, args.output, args.architecture)
