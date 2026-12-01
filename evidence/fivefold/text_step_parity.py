"""Interleave cached requests through the direct text step and the original HF entry."""

import argparse
import importlib
import json
from pathlib import Path
import sys
from types import ModuleType

import torch

from axonmill.package import package_hashes
from axonmill.source import digest


@torch.inference_mode()
def check(package, panel):
    name = "_axonmill_text_step_check"
    module = ModuleType(name)
    module.__path__ = [str(package.resolve())]
    sys.modules[name] = module
    worker = importlib.import_module(name + ".model").Worker(dict(root=package, plan=dict(context=4096)))
    iface = worker.model
    body = iface.model.language_model
    cases = []
    body_calls = []
    hook = body.register_forward_pre_hook(lambda *args: body_calls.append(1))
    try:
        for width in (127, 297, 1024, 2047):
            for batch, padded in ((1, False), (4, False), (4, True)):
                rows = [json.loads(line)["input_ids"] for line in panel.read_text().splitlines()]
                rows = [r for r in rows if len(r) > width + 8][:batch]
                if len(rows) != batch:
                    raise ValueError("too few independent long prefixes for this batch")
                lengths = [width - (3 * lane if padded else 0) for lane in range(batch)]
                state = worker.open("rsi-generate", dict(input_ids=[r[:n] for r, n in zip(rows, lengths)],
                                                        output_tokens=9))
                mask = state.mask
                caches = [iface(input_ids=state.ids, attention_mask=mask, use_cache=True,
                                logits_to_keep=1).past_key_values for _ in range(2)]
                count = 0
                worst, equal = 0., True
                for step in range(8):
                    token = torch.tensor([[r[n + step]] for r, n in zip(rows, lengths)], device="cuda")
                    if mask is not None:
                        mask = torch.cat((mask, torch.ones_like(mask[:, :1])), 1)
                    logits = []
                    for method, cache in zip((iface.forward.__wrapped__, iface), caches):
                        before = len(body_calls)
                        out = method(input_ids=token, attention_mask=mask, past_key_values=cache,
                                     use_cache=True, logits_to_keep=1)
                        count += len(body_calls) == before
                        logits.append(out.logits)
                    equal &= torch.equal(*logits)
                    p, q = (t.double().log_softmax(-1) for t in logits)
                    worst = max(worst, (p.exp() * (p - q)).sum(-1).max().item())
                cases.append(dict(batch=batch, width=width, padded=padded, steps=8, fast_calls=count,
                                  logits_equal=equal, worst_kl=worst))
    finally:
        hook.remove()
    return dict(cases=cases, package=package_hashes(package), panel_sha256=digest(panel))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("package", "panel", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    result = check(args.package, args.panel)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if any(c["fast_calls"] != c["steps"] or not c["logits_equal"] for c in result["cases"]):
        raise SystemExit("direct cached text step differs from the reference entry")
