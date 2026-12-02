"""Measure rank-corrected gate projections with the BF16 subspace folded into one native FP4 GEMM."""

import argparse
import json
from pathlib import Path

import torch
import triton
from flashinfer.gemm.gemm_base import _b12x_gemm_fp4_runner
from torchao.prototype.mx_formats.utils import from_blocked, to_blocked

from axonmill.compilers.folded_gate import tail
from axonmill.package import package_hashes
from axonmill.runtime.blockscaled_matmul import Matmul
from axonmill.runtime.folded_gate import _input
from axonmill.source import digest

from .exact_bank import load_worker
from .fp4_input_pair import capture_gates, graph_ms


class Folded:
    def __init__(self, gate, matmul, terms):
        self.gate, self.matmul, self.terms = gate, matmul, terms
        self.k, self.r = gate.down.shape
        self.n = gate.up.size(0)
        if self.r != 32 or self.k % 128 or not gate.down.is_contiguous():
            raise ValueError("requires contiguous rank-32 calibration and aligned input widths")
        # Raise the global multiplier by an exact power of two to leave room
        # for both latent operands. Audit the rescaling of every primary block.
        boost = 16
        self.alpha = gate.alpha.item() * boost
        self.alpha_device = gate.alpha * boost
        self.runner = _b12x_gemm_fp4_runner(12, 0, False, torch.bfloat16, True)
        primary = from_blocked(gate.blocks, self.n, self.k // 16).view(torch.float8_e4m3fn).float()
        scaled = (primary / boost).to(torch.float8_e4m3fn)
        self.rescaled = (scaled.float() * boost != primary).sum().item()
        self.factor, hi, a, lo, b = tail(gate.up, boost)
        cs = [hi, hi]
        ss = [a, a]
        if terms == 4:
            cs.extend([lo, lo])
            ss.extend([b, b])
        self.codes = torch.cat([gate.codes, *cs], 1).contiguous()
        self.blocks = to_blocked(torch.cat([scaled.view(torch.uint8), *ss], 1)).flatten()

    def prepare(self, x, mode, tile):
        m = x.size(0)
        padded = triton.cdiv(m, 128) * 128
        physical = triton.cdiv(m, 16) * 16
        width = self.k + self.r * self.terms
        a = x.new_empty((physical, width // 2), dtype=torch.uint8)
        sf = a.new_empty(padded * (width // 16))
        low = x @ self.gate.down if mode == "mm" else x
        _input[(padded // 16, self.k // tile + 1)](
            x,
            self.gate.down,
            low,
            self.gate.scale,
            a,
            sf,
            m,
            physical,
            self.k,
            self.r,
            self.factor,
            16,
            tile,
            mode == "mm",
            self.terms,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return a, sf

    def arguments(self, a, sf, out):
        return [a, self.codes.T, sf, self.blocks, self.alpha_device, None, out, None, None, None]

    def run(self, x, mode="fused", tile=128, tactic=None):
        a, sf = self.prepare(x, mode, tile)
        out = x.new_empty((a.size(0), self.n))
        if tactic is None:
            self.matmul.project(a, self.codes, sf, self.blocks, self.alpha, 2 * a.size(1), out)
        else:
            self.runner.forward(self.arguments(a, sf, out), tactic=tactic)
        return out[: len(x)]


@torch.inference_mode()
def study(package, panel, library):
    model = load_worker(package, "folded_gate").model
    rows = list(map(json.loads, panel.read_text().splitlines()[:4]))
    mlt = Matmul(library)
    results = {}
    for role, (name, gate, pool) in capture_gates(model, rows).items():
        variants = {t: Folded(gate, mlt, t) for t in (2, 4)}
        scores = {}
        for m in (297, 320, 1024, 1208, 4096):
            x = pool[torch.arange(m, device="cuda") % len(pool)].contiguous()
            reference = gate(x).float()
            orig = graph_ms(lambda: gate(x))
            scores[m] = {"parent_ms": orig, "alternatives": []}
            for terms, folded in variants.items():
                for mode in ("mm", "fused"):
                    for tile in (64, 128, 256):
                        call = lambda: folded.run(x, mode, tile)
                        y = call().float()
                        err = ((y - reference).norm() / reference.norm()).item()
                        ms = graph_ms(call)
                        scores[m]["alternatives"].append(
                            dict(
                                terms=terms,
                                input_path=mode,
                                tile=tile,
                                ms=ms,
                                relative_rms=err,
                                speedup=orig / ms,
                            )
                        )
                selected = min(
                    (z for z in scores[m]["alternatives"] if z["terms"] == terms), key=lambda z: z["ms"]
                )
                source, tile = selected["input_path"], selected["tile"]
                a, sf = folded.prepare(x, source, tile)
                out = x.new_empty(a.size(0), folded.n)
                args = folded.arguments(a, sf, out)
                for tactic in folded.runner.get_valid_tactics(args, None):
                    call = lambda: folded.run(x, source, tile, tactic=tactic)
                    y = call().float()
                    err = ((y - reference).norm() / reference.norm()).item()
                    ms = graph_ms(call)
                    scores[m]["alternatives"].append(
                        dict(
                            terms=terms,
                            input_path=source,
                            tile=tile,
                            gemm_tile=tactic,
                            ms=ms,
                            relative_rms=err,
                            speedup=orig / ms,
                        )
                    )
            eligible = [z for z in scores[m]["alternatives"] if z["terms"] == 4 and z["relative_rms"] < 0.02]
            if not eligible:
                raise ValueError(f"no faithful four-term projection for {role}/{m}")
            best = min(eligible, key=lambda t: t["ms"])
            print(role, m, best, flush=True)
        results[role] = dict(
            layer=name,
            rows=scores,
            rescaled_primary_blocks=variants[4].rescaled,
            original_primary_blocks=gate.up.size(0) * gate.down.size(0) // 16,
        )
    return dict(
        package=package_hashes(package),
        panel=digest(panel),
        library=digest(library),
        ids=[r["id"] for r in rows],
        results=results,
        device=torch.cuda.get_device_name(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("package", "panel", "library", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(study(a.package, a.panel, a.library), indent=2, allow_nan=False) + "\n")
