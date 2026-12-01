"""Test activation-scale selection on a complete calibrated prefill model before promotion."""

import argparse
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from axonmill.package import package_hashes
from .head_alignment import measure as alignment
from .precision_frontier import expand, speed


def study(run, recipe, calibrations, counts):
    parent = run / "packages" / recipe
    with TemporaryDirectory(dir=run.parent, prefix="adaptive-input-") as tmp:
        root = Path(tmp)
        package = root / "packages" / "adaptive"
        control = root / "packages" / "control"
        expand(parent, control, calibrations, counts)
        before = package_hashes(control)
        expand(parent, package, calibrations, counts, adaptive=True)
        base = run / "packages/base"
        (package.parent / "base").symlink_to(base.resolve())
        (root / "fidelity-panels").symlink_to((run / "fidelity-panels").resolve())
        rates = speed(base, package, run / "panels")
        print("BF16 prefill ratios", {k:v["ratio"] for k,v in rates.items()}, flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        direct = speed(control, package, run / "panels")
        gc.collect()
        torch.cuda.empty_cache()
        quality = {}
        for candidate in ("control", "adaptive"):
            quality[candidate] = alignment(root, candidate, None)
            gc.collect()
            torch.cuda.empty_cache()
        return dict(parent=package_hashes(parent), expanded=before, counts=counts, rates=rates,
                    direct=direct, quality=quality)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("recipe")
    p.add_argument("output", type=Path)
    p.add_argument("--calibrations", type=Path, nargs=2, required=True)
    p.add_argument("--counts", type=int, nargs=2, default=[24,18])
    a = p.parse_args()
    a.output.write_text(json.dumps(study(a.run, a.recipe, a.calibrations, a.counts),
                                   indent=2, allow_nan=False) + "\n")
