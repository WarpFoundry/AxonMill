"""Check native unit-pair rotations against the exported BF16 factors."""
import argparse
import json
from pathlib import Path

import torch

from .hybrid_export import rotary_factors
from .node_error import read_tensor


def compare(stream, positions, span, theta):
    actual = read_tensor(stream, theta, positions.numel(), span)
    if not torch.isfinite(actual).all():
        raise ValueError("nonfinite rotation")
    c, s = rotary_factors(positions, span, float(theta), torch.bfloat16)
    expected = torch.cat((c, s), dim=-1).squeeze(1).cpu()
    mismatch = actual != expected
    return dict(span=span, theta=theta, elements=actual.numel(),
                different=int(mismatch.sum()),
                first_row=int(mismatch.any(dim=1).nonzero()[0, 0]) if mismatch.any() else None)


def replay(stream, device):
    positions = torch.arange(8192, device=device, dtype=torch.float32)
    records = [compare(stream, positions, span, theta)
               for span in (32, 64, 96, 128, 256) for theta in (10000, 10000000)]
    if stream.read(1):
        raise ValueError("unexpected trailing rotation data")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    with args.capture.open("rb") as stream:
        report = replay(stream, "cuda")
    print(json.dumps(report, indent=2))
    if any(row["different"] for row in report):
        raise SystemExit(1)
