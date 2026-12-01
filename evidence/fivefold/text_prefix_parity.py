"""Compare whole-prefix replay with the regular entry across live, interleaved requests."""

import argparse
import importlib
import json
import math
from pathlib import Path
import sys
from types import ModuleType

import torch

from axonmill.package import package_hashes
from axonmill.source import digest


def kl(logits):
    p, q = [x.double().log_softmax(-1) for x in logits]
    divergence = (p.exp() * (p - q)).sum().item()
    if not math.isfinite(divergence):
        raise ValueError("non-finite full-vocabulary KL")
    return max(0., divergence)


@torch.inference_mode()
def check(package, panel):
    name = "_axonmill_prefix_check"
    module = ModuleType(name)
    module.__path__ = [str(package.resolve())]
    sys.modules[name] = module
    worker = importlib.import_module(name + ".model").Worker(dict(root=package, plan=dict(context=4096)))
    model = worker.model
    cases = []
    records = [r for r in map(json.loads, panel.read_text().splitlines()) if len(r["input_ids"]) > 1040]
    calls = []
    hook = model.model.language_model.register_forward_pre_hook(lambda *args: calls.append(1))
    opts = dict(use_cache=True, logits_to_keep=1)
    try:
        for i, length in enumerate((297, 1024, 301, 1023, 320, 769, 768, 191, 321, 1025)):
            row = records[i]
            ids = torch.tensor([row["input_ids"][:length]], device="cuda")
            ref = model.forward.__wrapped__(input_ids=ids, **opts)
            before = len(calls)
            opt = model(input_ids=ids, **opts)
            graphed = len(calls) == before
            first = kl([ref.logits, opt.logits])
            # Disturb all graph outputs with another request before decoding the first one.
            other = torch.tensor([records[i + 1]["input_ids"][:length]], device="cuda")
            model(input_ids=other, **opts)
            scores = []
            for step in range(8):
                token = torch.tensor([[row["input_ids"][length + step]]], device="cuda")
                ref = model.forward.__wrapped__(input_ids=token, past_key_values=ref.past_key_values, **opts)
                opt = model(input_ids=token, past_key_values=opt.past_key_values, **opts)
                scores.append(kl([ref.logits, opt.logits]))
            cases.append(dict(id=row["id"], length=length, graphed=graphed,
                              prefill_kl=first, cached_kl=scores))
    finally:
        hook.remove()
    return dict(panel_sha256=digest(panel), package=package_hashes(package), cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("package", "panel", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    result = check(args.package, args.panel)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    expected = {297, 1024, 301, 1023, 320, 769}
    if {case["length"] for case in result["cases"] if case["graphed"]} != expected:
        raise SystemExit("whole-prefix and fallback cases did not follow the expected paths")
