"""Package fitted SwiGLU residual columns for the exact source and parent weights."""

import os
import shutil
from pathlib import Path

from safetensors import safe_open

from ..source import digest
from .nvfp4_overlay import build_library


def apply(root, stage):
    source = Path(os.path.expandvars(stage["calibration"]))
    if digest(source) != stage["sha256"]:
        raise ValueError("residual-column calibration checksum changed")
    names = stage["names"]
    if not names or len(set(names)) != len(names) or stage["minimum_rows"] < 32:
        raise ValueError("invalid residual-column routing")
    with safe_open(source, framework="pt") as tensors:
        meta = tensors.metadata()
        if meta["source"] != digest(root / "source.json") or meta["fp8"] != digest(root / "fp8.safetensors"):
            raise ValueError("residual columns were fitted to different weights")
        for name in names:
            if any(name + "." + k not in tensors.keys() for k in ("codes", "blocks", "groups", "scale")):
                raise ValueError(f"incomplete residual-column calibration for {name}")
    if not all((root / p).exists() for p in ("fp8.py", "tiled_mlp.py", "text_prefill.py")):
        raise ValueError("the measured gate, tiled and graph paths are required")
    build_library(root)
    shutil.copyfile(source, root / "residual_columns.safetensors")
    shutil.copyfile(Path(__file__).parents[1] / "runtime/residual_columns.py", root / "residual_columns.py")
    return [dict(module="residual_columns", names=names, minimum_rows=stage["minimum_rows"])]
