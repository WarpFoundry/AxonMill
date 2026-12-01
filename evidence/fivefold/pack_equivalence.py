"""Compare both adaptive packers at every participating layer on held-out activations."""

import argparse
import json
from pathlib import Path

import torch
import triton

from axonmill.package import package_hashes
from axonmill.source import digest
from .exact_bank import load_worker


@torch.inference_mode()
def study(run, candidate):
    package = run / "packages" / candidate
    worker = load_worker(package, "pack_equivalence")
    observed = {}
    example = None

    def wrap(name, gate):
        original = gate.hardware_pack
        sums = torch.zeros(4, dtype=torch.long, device="cuda")
        observed[name] = sums

        def pack(x, codes, scales):
            nonlocal example
            if not original(x, codes, scales):
                return False
            m, k = x.shape
            rc, rs = torch.empty_like(codes), torch.empty_like(scales)
            gate.quantize[(triton.cdiv(k, 64), triton.cdiv(m, 128))](
                x,
                gate.scale,
                rc,
                rs,
                *x.stride(),
                m,
                k,
                USE_TENSOR_SCALE=True,
                MASK_SCALES=(m % 128 != 0 or k % 64 != 0),
            )
            dc = codes != rc
            ds = scales.view(torch.uint8) != rs.view(torch.uint8)
            sums[:2] += torch.stack((dc.sum(), ds.sum()))
            sums[2] += codes.numel()
            sums[3] += scales.numel()
            if example is None and ds.any().item():
                offset = ds.flatten().nonzero()[0].item()
                tile, j = divmod(offset, 512)
                row_tile, group_tile = divmod(tile, k // 64)
                lane, within = divmod(j, 16)
                quarter, g = divmod(within, 4)
                row = row_tile * 128 + quarter * 32 + lane
                start = (group_tile * 4 + g) * 16
                example = dict(
                    name=name,
                    m=m,
                    k=k,
                    gain=gate.scale.item(),
                    values=x[row, start : start + 16].tolist(),
                    native=scales.view(torch.uint8).flatten()[offset].item(),
                    reference=rs.view(torch.uint8).flatten()[offset].item(),
                )
            return True

        gate.hardware_pack = pack

    for name, module in worker.model.named_modules():
        gate = getattr(module, "svd_prefill", None) or getattr(module, "_axon_input_pair_gate", None)
        if gate and gate.hardware_pack:
            wrap(name, gate)
    if not observed:
        raise ValueError("expected bound hardware packers")
    checks = {}
    for bank in ("flat", "agent"):
        file = run / "fidelity-panels" / f"confirm-{bank}.jsonl"
        rows = [r for r in map(json.loads, file.read_text().splitlines()) if len(r["input_ids"]) >= 128][:8]
        checks[bank] = dict(panel=digest(file), ids=[r["id"] for r in rows])
        for row in rows:
            ids = torch.tensor([row["input_ids"][:1024]], device="cuda")
            worker.model.base_model(input_ids=ids, use_cache=False)
    totals = torch.stack(list(observed.values())).sum(0).tolist()
    print("different and compared code/scale bytes", totals, "first differing block", example, flush=True)
    return dict(
        package=package_hashes(package),
        checks=checks,
        layer_counts={k: t.tolist() for k, t in observed.items()},
        totals=totals,
        first_different_block=example,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("candidate")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(study(a.run, a.candidate), indent=2, allow_nan=False) + "\n")
