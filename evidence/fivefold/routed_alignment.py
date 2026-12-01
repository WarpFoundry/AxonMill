"""Refit an output correction on the actual routed prefix and disjoint batched trajectories."""

import argparse
import gc
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from axonmill.source import digest

from .batch_precision_catalog import choose
from .distill_alignment import measure as distill
from .head_alignment import measure as align


def train(run, candidate, extra, export, timing=None):
    source = run / "packages" / candidate
    recipe = json.loads((source / "recipe.json").read_text())
    prefix = {}
    for key, marker in (("stages", "plugin"), ("bindings", "module")):
        index = next(
            (i for i, entry in enumerate(recipe[key]) if entry[marker] == "head_alignment"), len(recipe[key])
        )
        prefix[key] = recipe[key][:index]
    if timing:
        mlp, gdn = sorted(
            (s for s in prefix["stages"] if s["plugin"] == "svd_gate"),
            key=lambda s: s.get("projection") == "gdn-input-pair",
        )
        (binding,) = [
            b for b in prefix["bindings"] if b["module"] == "svd_gate" and b["names"] == mlp["names"]
        ]
        route = choose(timing, mlp["names"], len(gdn["names"]))
        mlp.update(eager_fp8=route, timing_sha256=digest(timing))
        binding.update(eager_fp8=route)
    if not any("eager_fp8" in stage for stage in prefix["bindings"]):
        raise ValueError("expected a prefill precision route before output alignment")
    manifest = json.loads((source / "muxrt_model.json").read_text())
    with TemporaryDirectory(dir=run.parent) as tmp:
        root = Path(tmp)
        parent = root / "packages" / "parent"
        parent.mkdir(parents=True)
        downstream = {"head_alignment.safetensors", "head_alignment.py", "stream_conv.py"}
        manifest["files"] = [name for name in manifest["files"] if name not in downstream]
        manifest["model"] = parent.name
        for name in manifest["files"]:
            if name != "recipe.json":
                path = parent / name
                path.parent.mkdir(parents=True, exist_ok=True)
                if timing and name == "svd_gate.py":
                    shutil.copyfile(
                        Path(__file__).resolve().parents[2] / "axonmill/runtime/svd_gate.py", path
                    )
                else:
                    os.link(source / name, path)
        (parent / "recipe.json").write_text(json.dumps(prefix, indent=2))
        (parent / "muxrt_model.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (parent.parent / "base").symlink_to((run / "packages/base").resolve())
        (root / "fidelity-panels").symlink_to((run / "fidelity-panels").resolve())
        first = align(root, "parent", export / "initial")
        gc.collect()
        torch.cuda.empty_cache()
        trained = distill(
            root, "parent", export / "initial/ridge0.1-rank128.safetensors", 12, export, extra, batched=True
        )
    return dict(initial=first, trained=trained)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("candidate")
    for key in ("extra", "export", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--timing", type=Path)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(train(a.run, a.candidate, a.extra, a.export, a.timing), indent=2, allow_nan=False) + "\n"
    )
