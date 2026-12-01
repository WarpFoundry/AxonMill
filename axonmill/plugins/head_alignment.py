"""Seal a fitted hidden-state correction for the exact source and quantized weights."""

import json
import os
from pathlib import Path
import shutil

from safetensors import safe_open

from ..source import digest


def apply(root, stage):
    path = Path(os.path.expandvars(stage["calibration"]))
    if digest(path) != stage["sha256"]:
        raise ValueError("output alignment calibration fingerprint changed")
    with safe_open(path, framework="pt") as weights:
        parent = json.loads(weights.metadata()["parent"])
        if set(weights.keys()) != {"down", "up"}:
            raise ValueError("output alignment requires a pair of fitted matrices")
        down, up = (weights.get_slice(k) for k in ("down", "up"))
        if (down.get_shape()[::-1] != up.get_shape() or len(up.get_shape()) != 2
                or down.get_dtype() != "F32" or up.get_dtype() != "F32"):
            raise ValueError("incompatible output alignment factors")
    inputs = {name for name in parent if name.endswith(".safetensors") or name == "source.json"}
    if "source.json" not in inputs or not any(name.endswith(".safetensors") for name in inputs):
        raise ValueError("missing output alignment source identity")
    if any(digest(root / name) != parent[name] for name in inputs):
        raise ValueError("output alignment belongs to a different set of deployed weights")
    shutil.copyfile(path, root / "head_alignment.safetensors")
    shutil.copyfile(Path(__file__).parents[1] / "runtime/head_alignment.py", root / "head_alignment.py")
    return [dict(module="head_alignment", parent_recipe=parent["recipe.json"])]
