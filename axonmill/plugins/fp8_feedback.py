"""Seal calibrated E4M3 codes against the original FP8 package and source."""

import json
import os
from pathlib import Path
import shutil

from safetensors import safe_open

from ..source import digest


def apply(root, stage):
    path = Path(os.path.expandvars(stage["calibration"]))
    if digest(path) != stage["sha256"]:
        raise ValueError("FP8 feedback calibration fingerprint changed")
    suffix = ".weight.codes"
    with safe_open(path, framework="pt") as fitted, safe_open(root / "fp8.safetensors", framework="pt") as original:
        metadata = fitted.metadata()
        if (not metadata or metadata.get("source") != digest(root / "source.json")
                or metadata.get("parent_fp8") != digest(root / "fp8.safetensors")):
            raise ValueError("FP8 feedback belongs to another source or weight package")
        names = []
        original_keys = set(original.keys())
        for key in sorted(fitted.keys()):
            if not key.endswith(suffix) or key not in original_keys:
                raise ValueError(f"calibration includes an unknown FP8 projection: {key}")
            a, b = fitted.get_slice(key), original.get_slice(key)
            if a.get_dtype() != "F8_E4M3" or a.get_dtype() != b.get_dtype() or a.get_shape() != b.get_shape():
                raise ValueError(f"incompatible FP8 feedback tensor: {key}")
            names.append(key.removesuffix(suffix))
    if not names:
        raise ValueError("empty FP8 feedback calibration")
    shutil.copyfile(path, root / "fp8_feedback.safetensors")
    shutil.copyfile(Path(__file__).parents[1] / "runtime/fp8_feedback.py", root / "fp8_feedback.py")
    return [dict(module="fp8_feedback", names=names)]
