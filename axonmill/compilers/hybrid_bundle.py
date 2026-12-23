"""Build one native block checkpoint or two verified frontend checkpoints."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import torch
from safetensors.torch import save_file

from .artifacts import sha
from .hybrid_export import capture
from .hybrid_plan import PREFILL_TAILS, WEIGHTS, configure_tails, lower, read_graph, require, write_onnx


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


def _paired(root, stage, capacity, prefill_tail, graph_rounding):
    """Consume only the private exports created by this build."""
    tokenizer = stage / "tokenizer.json"
    checkpoints = {}
    for kind in ("pt2", "onnx"):
        graph = root / f"decoder.{kind}"
        model, weights = read_graph(graph)
        plan = lower(model, weights)
        configure_tails(plan, prefill_tail, graph_rounding=graph_rounding)
        require(plan["dimensions"]["max_position_embeddings"] == capacity, "capacity mismatch")
        destination = stage / kind
        destination.mkdir()
        # The export digest is already recorded. Release the archive before
        # writing the lowered weights so only two full copies need disk space.
        graph.unlink()
        if kind == "pt2":
            save_file(weights, destination / WEIGHTS)
        del model, weights
        if kind == "onnx":
            (root / WEIGHTS).rename(destination / WEIGHTS)
        shutil.copyfile(tokenizer, destination / tokenizer.name)
        (destination / "config.json").write_text(json.dumps(plan, indent=2, allow_nan=False))
        checkpoints[kind] = {p.name: sha(p) for p in sorted(destination.iterdir())}
    require(checkpoints["pt2"] == checkpoints["onnx"], "different lowered checkpoints")
    tokenizer.unlink()
    return checkpoints


def build(source, output, capacity=1024, *, paired=False, prefill_tail=None, graph_rounding=False):
    require(prefill_tail is None or prefill_tail in PREFILL_TAILS, "invalid prefill tail policy")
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
        if paired:
            exports = {p.name: sha(p) for p in (pt2, onnx)}
            checkpoints = _paired(root, stage, capacity, prefill_tail, graph_rounding)
            stage.rename(output)
            report = dict(exports=exports, checkpoints=checkpoints)
            if prefill_tail is not None or graph_rounding:
                report["execution"] = dict(prefill_tail=prefill_tail,
                                           rounding="graph" if graph_rounding else "native")
            return report
        plan = verify(pt2, onnx)
        configure_tails(plan, prefill_tail, graph_rounding=graph_rounding)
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
    parser.add_argument("--graph-rounding", action="store_true", help="preserve graph gate and rotary rounding")
    parser.add_argument("--prefill-tail", choices=PREFILL_TAILS,
                        help="record an explicit projection order for every decoder block")
    parser.add_argument("--paired", action="store_true",
                        help="write separate pt2 and onnx checkpoints after verifying matching files")
    args = parser.parse_args(argv)
    print(json.dumps(build(args.source, args.output, args.capacity, paired=args.paired,
                           prefill_tail=args.prefill_tail, graph_rounding=args.graph_rounding), indent=2))


if __name__ == "__main__":
    main()
