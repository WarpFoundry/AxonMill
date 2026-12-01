"""Prepare measured SM120 FP8 tiles at admission with the package's output scale."""

from importlib.metadata import version

import torch
from flashinfer.gemm.gemm_mm_mxfp8_cute_dsl import _B12X_MM_MXFP8_KERNEL_CACHE, _b12x_gemm_mxfp8_runner


def prepare(layers, scales, stage):
    if any(version(lib) != required for lib, required in stage["versions"].items()):
        raise ValueError("the measured B12x tactics require the recorded kernel versions")
    runner = _b12x_gemm_mxfp8_runner(12, 0, False, torch.bfloat16)
    shapes = {(op.out_features, op.in_features): op for op in layers}
    plans = {}
    for entry in stage["routes"]:
        m, n, k = entry["shape"]
        op = shapes.get((n, k))
        if op is None:
            raise ValueError(f"the measured B12x weight geometry {(n, k)} is absent")
        x = op.w.new_zeros((m, k))
        out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        args = [x, op.w.T, scales, scales, None, out, None]
        tactic = (tuple(entry["tile"]), (1, 1), entry["swap"], entry["prefetch"], "sm120", None)
        if tactic not in runner.get_valid_tactics(args, None):
            raise ValueError(f"unsupported B12x tactic for {(m, n, k)}")
        runner.forward(args, tactic=tactic)
        key = (x.device.index, (32, *tactic, False, out.dtype))
        compiled, _ = _B12X_MM_MXFP8_KERNEL_CACHE[key]
        plans.setdefault((n, k), {})[m] = (compiled, (m+127)//128, (n+127)//128, (k+127)//128)
    return plans
