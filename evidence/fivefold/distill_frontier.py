"""Fit both stages of output compensation on one freshly expanded production recipe."""

import argparse
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .distill_alignment import measure as distill
from .head_alignment import measure as align
from .precision_frontier import expand, catalog


def train(run, recipe, calibrations, counts, extra, export, epochs):
    with TemporaryDirectory(dir=run.parent, prefix="distill-frontier-") as tmp:
        root = Path(tmp)
        pkg = root / "packages" / "frontier"
        expand(run/"packages"/recipe, pkg, calibrations, counts, adaptive=True)
        (pkg.parent/"base").symlink_to((run/"packages/base").resolve())
        (root/"fidelity-panels").symlink_to((run/"fidelity-panels").resolve())
        init = export/"initial"
        first = align(root, "frontier", init)
        gc.collect()
        torch.cuda.empty_cache()
        fitted = distill(root, "frontier", init/"ridge0.1-rank128.safetensors", epochs, export, extra)
    return dict(counts=counts, initial=first, distilled=fitted)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("recipe")
    p.add_argument("output",type=Path)
    p.add_argument("--calibrations",nargs=2,required=True,type=Path)
    p.add_argument("--counts",nargs=2,required=True,type=int)
    p.add_argument("--extra-panel",type=Path,required=True)
    p.add_argument("--export",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=12)
    p.add_argument("--catalog",type=Path,required=True)
    p.add_argument("--parent-strategy",required=True)
    p.add_argument("--catalog-output",type=Path,required=True)
    a=p.parse_args()
    spec = catalog(json.loads(a.catalog.read_text()), a.parent_strategy, a.calibrations, a.counts, True)
    a.catalog_output.write_text(json.dumps(spec,indent=2)+"\n")
    report = train(a.run,a.recipe,a.calibrations,a.counts,a.extra_panel,a.export,a.epochs)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report["distilled"]["means"],flush=True)
