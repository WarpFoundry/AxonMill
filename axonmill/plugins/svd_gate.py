"""Seal the compatible subset of a calibrated NVFP4 + BF16 residual artifact."""

from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil

from safetensors import safe_open
from safetensors.torch import save_file
from ..source import digest


def apply(root, stage):
    path = Path(os.path.expandvars(stage["calibration"]))
    if digest(path) != stage["sha256"]:
        raise ValueError("SVD calibration file fingerprint changed")
    names = stage["names"]
    if not names or len(set(names)) != len(names):
        raise ValueError("expected unique selected projection names")
    with safe_open(path, framework="pt") as pack:
        meta = json.loads(pack.metadata()["calibration"])
        if (meta["source"] != digest(root / "source.json") or meta["fp8"] != digest(root / "fp8.safetensors")
                or not set(names) <= set(meta["names"])):
            raise ValueError("SVD factors do not match this checkpoint and quantization")
        tensors = {f"{name}.{key}": pack.get_tensor(f"{name}.{key}") for name in names
                   for key in ("codes", "blocks", "scale", "alpha", "down", "up")}
        save_file(tensors, root / "svd_gate.safetensors")
    shutil.copyfile(Path(__file__).parents[1] / "runtime/svd_gate.py", root / "svd_gate.py")
    return [dict(module="svd_gate", names=names, rank=meta["rank"], versions={
        lib: version(lib) for lib in ("flashinfer-python", "torchao", "nvidia-cutlass-dsl")})]
