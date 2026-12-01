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
    target = stage.get("projection", "mlp-gate-up")
    if target not in ("mlp-gate-up", "gdn-input-pair"):
        raise ValueError("unsupported compensated projection")
    filename = "svd_gdn_pair.safetensors" if target == "gdn-input-pair" else "svd_gate.safetensors"
    with safe_open(path, framework="pt") as pack:
        meta = json.loads(pack.metadata()["calibration"])
        available = {key.removesuffix(".codes") for key in pack.keys() if key.endswith(".codes")}
        if (meta.get("projection", "mlp-gate-up") != target or meta["source"] != digest(root / "source.json") or meta["fp8"] != digest(root / "fp8.safetensors")
                or not set(names) <= available):
            raise ValueError("SVD factors do not match this checkpoint and quantization")
        tensors = {f"{name}.{key}": pack.get_tensor(f"{name}.{key}") for name in names
                   for key in ("codes", "blocks", "scale", "alpha", "down", "up")}
        save_file(tensors, root / filename)
    shutil.copyfile(Path(__file__).parents[1] / "runtime/svd_gate.py", root / "svd_gate.py")
    binding = dict(module="svd_gate", names=names, rank=meta["rank"], versions={
        lib: version(lib) for lib in ("flashinfer-python", "torchao", "nvidia-cutlass-dsl")})
    if "activation_scaling" in stage:
        if stage["activation_scaling"] != "minimum-block-mse":
            raise ValueError("unknown FP4 activation scaling policy")
        if any(route.get("prepare") for route in stage.get("sm120_routes", ())):
            raise ValueError("fused preparation requires absmax activation scaling")
        shutil.copyfile(Path(__file__).parents[1] / "runtime/adaptive_fp4_input.py", root / "adaptive_fp4_input.py")
        binding["activation_scaling"] = stage["activation_scaling"]
    if stage.get("sm120_routes"):
        shutil.copyfile(Path(__file__).parents[1] / "runtime/fp4_input_kernel.py", root / "fp4_input_kernel.py")
        binding["sm120_routes"] = stage["sm120_routes"]
        binding["versions"].update(stage["route_versions"])
    if "eager_fp8" in stage:
        route = stage["eager_fp8"]
        if (target != "mlp-gate-up" or not set(route["names"]) <= set(names)
                or route["batch"] < 2 or not 1 < route["min_tokens"] <= route["max_tokens"]):
            raise ValueError("invalid batched MLP precision route")
        binding["eager_fp8"] = route
    if target == "gdn-input-pair":
        binding["projection"] = target
    return [binding]
