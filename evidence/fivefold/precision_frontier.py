"""Measure how much wider compensated four-bit coverage can save before a full catalog build."""

import argparse
import gc
import json
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open

from axonmill.package import package_hashes
from axonmill.plugins.svd_gate import apply
from axonmill.source import digest
from .exact_bank import load_worker
from .head_alignment import measure as align


def expanded_names(calibration, count, current):
    with safe_open(calibration, framework="pt") as f:
        meta = json.loads(f.metadata()["calibration"])
    names = meta.get("names") or [f"model.language_model.layers.{i}.linear_attn" for i in meta["order"]]
    if current != names[:len(current)] or not len(current) <= count <= len(names):
        raise ValueError("requested selection does not extend the parent calibrations")
    return names[:count]


def catalog(spec, parent, calibrations, counts, adaptive=False):
    name = parent + "-g%d-r%d" % tuple(counts)
    if adaptive:
        name += "-adaptive"
    members = list(spec["strategies"][parent])
    for path,count in zip(calibrations,counts,strict=True):
        checksum = digest(path)
        old, = [key for key in members if spec["operators"][key].get("sha256") == checksum
                and spec["operators"][key]["plugin"] == "svd_gate"]
        stage = spec["operators"][old]
        key = old + "-frontier-" + str(count)
        if adaptive:
            key += "-adaptive"
        spec["operators"][key] = dict(stage,names=expanded_names(path,count,stage["names"]))
        if adaptive:
            spec["operators"][key]["activation_scaling"] = "minimum-block-mse"
        spec["requirements"][key] = spec["requirements"][old]
        members[members.index(old)] = key
    spec["strategies"][name] = members
    return spec


def expand(parent, destination, calibrations, counts, adaptive=False):
    manifest = json.loads((parent / "muxrt_model.json").read_text())
    recipe = json.loads((parent / "recipe.json").read_text())
    rewritten = {"svd_gate.py", "svd_gate.safetensors", "svd_gdn_pair.safetensors", "recipe.json"}
    destination.mkdir(parents=True)
    for name in manifest["files"]:
        if name not in rewritten:
            target = destination / name
            target.parent.mkdir(exist_ok=True, parents=True)
            os.link(parent / name, target)
    for path, count in zip(calibrations, counts, strict=True):
        checksum = digest(path)
        stage, = [s for s in recipe["stages"] if s.get("sha256") == checksum and s["plugin"] == "svd_gate"]
        old = list(stage["names"])
        names = expanded_names(path,count,old)
        binding_index, = [i for i,b in enumerate(recipe["bindings"]) if b.get("names") == old and b["module"]=="svd_gate"]
        if adaptive:
            stage["activation_scaling"] = "minimum-block-mse"
        stage["names"] = names
        # Seal using the production plugin and preserve the portable path in the recipe.
        binding, = apply(destination, dict(stage,calibration=str(path.resolve())))
        recipe["bindings"][binding_index] = binding
    (destination / "recipe.json").write_text(json.dumps(recipe,indent=2))
    if adaptive and "adaptive_fp4_input.py" not in manifest["files"]:
        manifest["files"].append("adaptive_fp4_input.py")
    manifest["model"] = destination.name
    (destination / "muxrt_model.json").write_text(json.dumps(manifest,indent=2)+"\n")


@torch.inference_mode()
def speed(base,candidate,panels):
    models = {role:load_worker(p,"frontier_"+role) for role,p in (("base",base),("candidate",candidate))}
    cases = {}
    for name in ("short","long"):
        path = panels / f"search-{name}.jsonl"
        rows = list(map(json.loads,path.read_text().splitlines()))[:4]
        for b in (1,4):
            payload = dict(input_ids=[r["input_ids"] for r in rows[:b]], output_tokens=1)
            samples = {role:[] for role in models}
            for i in range(9):
                order = list(models) if i%2 == 0 else list(reversed(models))
                for role in order:
                    worker = models[role]
                    state = worker.open("rsi-generate",payload)
                    worker.step(state)
                    if i>=2:
                        samples[role].append(state.prefill)
            cases[f"{name}/b{b}"] = dict(seconds=samples,ratio=median(samples["base"])/median(samples["candidate"]),
                                          ids=[r["id"] for r in rows[:b]],sha256=digest(path))
    return cases


def study(run, recipe, calibrations, counts, export=None, adaptive=False):
    parent = run / "packages" / recipe
    with TemporaryDirectory(dir=run.parent,prefix="frontier-") as temp:
        root = Path(temp)
        candidate = root / "packages" / "probe"
        expand(parent,candidate,calibrations,counts,adaptive)
        (candidate.parent / "base").symlink_to((run / "packages/base").resolve())
        (root / "fidelity-panels").symlink_to((run / "fidelity-panels").resolve())
        cases = speed(candidate.parent / "base",candidate,run/"panels")
        print("prefill", {k:v["ratio"] for k,v in cases.items()},flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        quality = align(root,"probe",export)
        return dict(counts=counts, parent=package_hashes(parent), prefill=cases, quality=quality)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("recipe")
    p.add_argument("output",type=Path)
    p.add_argument("--calibrations",nargs=2,required=True,type=Path)
    p.add_argument("--counts",nargs=2,required=True,type=int)
    p.add_argument("--export",type=Path)
    p.add_argument("--catalog",type=Path)
    p.add_argument("--parent-strategy")
    p.add_argument("--catalog-output",type=Path)
    p.add_argument("--adaptive", action="store_true")
    a=p.parse_args()
    if a.catalog:
        if not a.parent_strategy or not a.catalog_output:
            p.error("catalog generation needs --parent-strategy and --catalog-output")
        spec=catalog(json.loads(a.catalog.read_text()),a.parent_strategy,a.calibrations,a.counts,a.adaptive)
        a.catalog_output.write_text(json.dumps(spec,indent=2)+"\n")
    a.output.write_text(json.dumps(study(a.run,a.recipe,a.calibrations,a.counts,a.export,a.adaptive),indent=2,allow_nan=False)+"\n")
