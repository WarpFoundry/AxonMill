"""Use SM120 block-scaled FP8 GEMMs with the existing quantized operands."""

from pathlib import Path
import shutil

import torch

from .nvfp4_overlay import build_library


def apply(root, stage):
    if torch.cuda.get_device_capability() != (12, 0) or not (root / "fp8.safetensors").is_file():
        raise ValueError("this MXFP8 path requires SM120 and packaged E4M3 projections")
    build_library(root, mxfp8=True)
    runtime = Path(__file__).resolve().parents[1] / "runtime"
    for name in ("mxfp8.py", "blockscaled_matmul.py"):
        shutil.copyfile(runtime / name, root / name)
    binding = dict(module="mxfp8", maximum_rows=stage["maximum_rows"])
    if "minimum_rows" in stage:
        binding["minimum_rows"] = stage["minimum_rows"]
    if "direct_minimum_rows" in stage:
        lower = stage["direct_minimum_rows"]
        if not 17 <= lower <= stage.get("minimum_rows", 17):
            raise ValueError("direct-output threshold must fit the native prefill range")
        binding["direct_minimum_rows"] = lower
    if "b12x" in stage:
        shutil.copyfile(runtime / "b12x.py", root / "b12x.py")
        binding["b12x"] = stage["b12x"]
    return [binding]
