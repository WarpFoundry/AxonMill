"""Attribute graph/ordinary differences using the original BF16 logits after interleaved prefixes."""

import argparse
import gc
import json
from pathlib import Path

import torch

from axonmill.package import package_hashes
from axonmill.source import digest
from .exact_bank import load_worker


@torch.inference_mode()
def collect(package, side, rows, lengths):
    model = load_worker(package, side).model
    options = dict(use_cache=True, logits_to_keep=1)
    outputs = {}
    methods = ["regular", "graph"] if side != "base" else ["regular"]
    for method in methods:
        forward = model.forward.__wrapped__ if method == "regular" and side != "base" else model.forward
        observations = []
        for i, length in enumerate(lengths):
            ids = torch.tensor([rows[i]["input_ids"]], device="cuda")
            pred = forward(input_ids=ids[:, :length], **options)
            logits = [pred.logits[0, -1].cpu()]
            other = torch.tensor([rows[i + 1]["input_ids"][:length]], device="cuda")
            forward(input_ids=other, **options)
            for t in range(length, length + 8):
                pred = forward(input_ids=ids[:, t:t + 1], past_key_values=pred.past_key_values, **options)
                logits.append(pred.logits[0, -1].cpu())
            observations.append(torch.stack(logits))
        outputs[method] = observations
    return outputs


def divergences(left, right):
    p, q = (v.cuda().double().log_softmax(-1) for v in (left, right))
    d = (p.exp() * (p - q)).sum(-1)
    if not d.isfinite().all():
        raise ValueError("non-finite prefix reference comparison")
    return d.clamp_min(0).tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for option in ("base", "retained", "alternative", "panel", "output"):
        ap.add_argument(option, type=Path)
    args = ap.parse_args()
    lengths = [297, 1024, 301, 1023, 320, 769, 768, 191, 321, 1025]
    rows = [r for r in map(json.loads, args.panel.read_text().splitlines()) if len(r["input_ids"]) > 1040]
    actual, identities = {}, {}
    for side in ("base", "retained", "alternative"):
        package = getattr(args, side)
        identities[side] = package_hashes(package)
        for name, scores in collect(package, side, rows, lengths).items():
            actual[f"{side}/{name}"] = scores
        gc.collect()
        torch.cuda.empty_cache()
    results = []
    for i, length in enumerate(lengths):
        pairs = [("base/regular", s) for s in actual if s != "base/regular"]
        pairs += [(f"{side}/regular", f"{side}/graph") for side in ("retained", "alternative")]
        pairs.append(("retained/graph", "alternative/graph"))
        scores = {f"{a} -> {b}": divergences(actual[a][i], actual[b][i]) for a, b in pairs}
        results.append(dict(id=rows[i]["id"], length=length, kl=scores))
    args.output.write_text(json.dumps(dict(packages=identities, panel_sha256=digest(args.panel), results=results,
                                           teacher_forced_cached_steps=8), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
