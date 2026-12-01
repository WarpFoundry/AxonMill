"""Seal a tested adaptive activation packing schedule alongside its calibrated gate."""

import shutil
from pathlib import Path


def apply(root, stage):
    bm, bk, warps = stage["tile"]
    if (
        not (root / "adaptive_fp4_input.py").is_file()
        or bm not in (8, 16, 32, 64, 128)
        or bk not in (64, 128, 256)
        or warps not in (4, 8)
        or stage["width"] % bk
    ):
        raise ValueError("invalid hardware adaptive packing schedule")
    shutil.copyfile(Path(__file__).parents[1] / "runtime/hardware_fp4_pack.py", root / "hardware_fp4_pack.py")
    return [dict(module="hardware_fp4_pack", tile=stage["tile"], width=stage["width"])]
