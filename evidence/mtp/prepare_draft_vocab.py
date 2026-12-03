"""Package full-vocabulary INT8 or group-64 INT4 proposal weights from a BF16 target tensor."""

import argparse
import json
from pathlib import Path
import shutil

from safetensors import safe_open
from safetensors.torch import save_file
import torch


def pack(source, tensor, output, bits=8):
    from axonmill.runtime.int8_decode import encode_rows, packed_layout
    with safe_open(source, framework="pt", device="cpu") as checkpoint:
        if tensor not in checkpoint.keys():
            raise ValueError(f"checkpoint has no tensor {tensor!r}")
        matrix = checkpoint.get_slice(tensor)
        if matrix.get_dtype() != "BF16":
            raise ValueError("expected BF16 vocabulary weights")
        n, k = matrix.get_shape()
        code_shape, scale_shape, code_dtype = packed_layout(n, k, bits)
        codes = torch.empty(code_shape, dtype=code_dtype)
        scales = torch.empty(scale_shape, dtype=torch.float32)
        for start in range(0, n, 2048):
            part = matrix[start:start + 2048]
            encoded, scale = encode_rows(part, bits)
            codes[start:start + len(part)].copy_(encoded)
            scales[start:start + len(part)].copy_(scale)
    save_file({"codes": codes, "scales": scales}, output,
              metadata={"format": f"axonmill-mtp-int{bits}-row-v1", "source_tensor": tensor})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("tensor", help="exact target vocabulary parameter name in the indexed checkpoint")
    p.add_argument("library", type=Path, help="AxonMill int8_decode.cu library for the deployed GPU")
    p.add_argument("output", type=Path)
    p.add_argument("--bits", type=int, choices=(4, 8), default=8)
    a = p.parse_args()
    idx = json.loads((a.checkpoint / "model.safetensors.index.json").read_bytes())
    source = a.checkpoint / idx["weight_map"][a.tensor]
    a.output.mkdir(parents=True, exist_ok=True)
    pack(source, a.tensor, a.output / f"draft-vocab-int{a.bits}.safetensors", a.bits)
    shutil.copyfile(a.library, a.output / "libint8_decode.so")
