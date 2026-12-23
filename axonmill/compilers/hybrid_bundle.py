"""Build one native block checkpoint from a verified export pair."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import torch

from .artifacts import sha
from .hybrid_export import capture
from .hybrid_plan import WEIGHTS, lower, read_graph, require, write_onnx


def verify(pt2, onnx):
    left, a = read_graph(pt2)
    right, b = read_graph(onnx)
    plan = lower(left, a)
    require(plan == lower(right, b), "different block plans")
    require(a.keys() == b.keys(), "different tensor sets")
    for name, x in a.items():
        y = b[name]
        require(x.shape == y.shape and x.dtype == y.dtype and
                torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)),
                f"different tensor bytes: {name}")
    return plan


def build(source, output, capacity=1024):
    require(not output.exists() and not output.is_symlink(), "destination exists")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        stage = root / "checkpoint"
        stage.mkdir()
        shutil.copyfile(source / "tokenizer.json", stage / "tokenizer.json")
        pt2, onnx = root / "decoder.pt2", root / "decoder.onnx"
        program = capture(source, capacity)
        torch.export.save(program, pt2)
        write_onnx(program, onnx)
        del program
        plan = verify(pt2, onnx)
        require(plan["dimensions"]["max_position_embeddings"] == capacity, "capacity mismatch")
        (stage / "config.json").write_text(json.dumps(plan, indent=2, allow_nan=False))
        # Reuse the validated external tensor file on the destination filesystem.
        (root / WEIGHTS).rename(stage / WEIGHTS)
        report = dict(exports={p.name: sha(p) for p in (pt2, onnx)},
                      checkpoint={p.name: sha(p) for p in sorted(stage.iterdir())})
        stage.rename(output)
        return report


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--capacity", type=int, default=1024)
    args = parser.parse_args(argv)
    print(json.dumps(build(args.source, args.output, args.capacity), indent=2))


if __name__ == "__main__":
    main()
