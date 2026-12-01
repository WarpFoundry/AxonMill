"""Measure hardware E2M1 scoring of competing block scales on real prefill operands."""

import argparse
import json
from pathlib import Path

import torch
import triton

from axonmill.package import package_hashes
from axonmill.runtime.hardware_fp4_pack import _pack
from axonmill.source import digest

from .exact_bank import load_worker
from .fp4_input_pair import capture_gates, graph_ms


@torch.inference_mode()
def study(package, panel):
    model = load_worker(package, "adaptive_hw").model
    rows = list(map(json.loads, panel.read_text().splitlines()[:4]))
    samples = capture_gates(model, rows)
    results = {}
    for role, (name, gate, pool) in samples.items():
        if "adaptive_fp4_input" not in gate.quantize.__module__:
            raise ValueError("requires the adaptive activation scale reference")
        for m in (301, 320, 1024, 1208, 1232, 4096):
            x = pool[torch.arange(m, device=pool.device) % len(pool)].contiguous()
            k = x.size(1)
            physical = triton.cdiv(m, 128) * 128
            codes = x.new_empty((m, k // 2), dtype=torch.uint8)
            scales = x.new_empty((physical, k // 16), dtype=torch.uint8)

            def original():
                gate.quantize[(k // 64, physical // 128)](
                    x,
                    gate.scale,
                    codes,
                    scales.view(torch.float8_e4m3fn),
                    *x.stride(),
                    m,
                    k,
                    USE_TENSOR_SCALE=True,
                    MASK_SCALES=physical != m,
                )

            original()
            expected = codes.clone(), scales.clone()
            reference_ms = graph_ms(original)
            trials = []
            for bm, bk, warps in (
                (8, 128, 4),
                (16, 128, 4),
                (16, 256, 4),
                (32, 128, 4),
                (32, 256, 8),
                (64, 128, 8),
                (128, 64, 4),
            ):

                def launch():
                    return _pack[(physical // bm, k // bk)](
                        x, gate.scale, codes, scales, m, k, bm, bk, num_warps=warps
                    )

                kernel = launch()
                trials.append(
                    dict(
                        tile=[bm, bk, warps],
                        ms=graph_ms(launch),
                        spills=kernel.n_spills,
                        unequal_codes=(codes != expected[0]).sum().item(),
                        unequal_scales=(scales != expected[1]).sum().item(),
                    )
                )
            results[f"{role}/{m}"] = dict(name=name, width=k, reference_ms=reference_ms, trials=trials)
            print(role, m, reference_ms, min(trials, key=lambda x: x["ms"]), flush=True)
    return dict(package=package_hashes(package), panel=digest(panel), results=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("package", "panel", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(study(a.package, a.panel), indent=2, allow_nan=False) + "\n")
