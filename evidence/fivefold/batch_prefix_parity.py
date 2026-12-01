"""Check each lane of the fixed-capacity prefix graph and later cached generation."""

import argparse
import importlib
import json
from pathlib import Path
import sys
from types import ModuleType

import torch

from axonmill.package import package_hashes
from axonmill.source import digest


def divergences(left, right):
    p = left.double().log_softmax(-1)
    q = right.double().log_softmax(-1)
    kl = (p.exp() * (p - q)).sum(-1)
    if not kl.isfinite().all():
        raise ValueError("non-finite batched prefix logits")
    return kl.clamp_min(0).flatten().tolist()


@torch.inference_mode()
def check(package, panel, capacities):
    name = "_axonmill_batched_prefix"
    module = ModuleType(name)
    module.__path__ = [str(package.resolve())]
    sys.modules[name] = module
    worker = importlib.import_module(name + ".model").Worker(dict(root=package, plan=dict(context=4096)))
    model = worker.model
    records = [r for r in map(json.loads, panel.read_text().splitlines()) if len(r["input_ids"]) > 1040]
    opts = dict(use_cache=True, logits_to_keep=1)
    calls = []
    handle = model.model.language_model.register_forward_pre_hook(lambda *args: calls.append(1))
    panels = [(297, (0, 1, 3, 12)), (1023, (0, 130, 50, 1)), (769, (0, 501, 160, 76))]
    for width in capacities:
        panels.extend(((width, (0, 0, 0, 0)), (width, (13, 150, 1, 0))))
    cases = []
    try:
        for i, (width, pads) in enumerate(panels):
            rows = records[i:i + 4]
            lens = [width - pad for pad in pads]
            state = worker.open("rsi-generate", dict(input_ids=[r["input_ids"][:n] for r, n in zip(rows, lens)],
                                                    output_tokens=9))
            mask = state.mask
            ref = model.forward.__wrapped__(input_ids=state.ids, attention_mask=mask, **opts)
            before = len(calls)
            opt = model(input_ids=state.ids, attention_mask=mask, **opts)
            graphed = len(calls) == before
            if graphed != (width in capacities):
                raise ValueError("unexpected graph eligibility")
            first = divergences(ref.logits, opt.logits)
            # Another request with different tokens must leave both retained caches intact.
            model(input_ids=torch.roll(state.ids, 2, 0), attention_mask=torch.roll(mask, 2, 0), **opts)
            cached = []
            for step in range(8):
                token = torch.tensor([[r["input_ids"][n + step]] for r, n in zip(rows, lens)], device="cuda")
                mask = torch.cat((mask, torch.ones_like(mask[:, :1])), 1)
                ref = model.forward.__wrapped__(input_ids=token, attention_mask=mask,
                                                past_key_values=ref.past_key_values, **opts)
                opt = model(input_ids=token, attention_mask=mask, past_key_values=opt.past_key_values, **opts)
                cached.append(divergences(ref.logits, opt.logits))
            cases.append(dict(width=width, lengths=lens, ids=[r["id"] for r in rows], graphed=graphed,
                              prefill_kl=first, cached_kl=cached))
    finally:
        handle.remove()
    return dict(capacities=capacities, cases=cases, package=package_hashes(package), panel_sha256=digest(panel))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("package", "panel", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--capacities", nargs="+", type=int, default=[320, 1024])
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    result = check(args.package, args.panel, args.capacities)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    peak = max(max(max(case["prefill_kl"]), max(max(row) for row in case["cached_kl"])) for case in result["cases"])
    if peak > 0.05:
        raise SystemExit(f"graph differs from eager path: maximum position KL {peak:.6f}")
