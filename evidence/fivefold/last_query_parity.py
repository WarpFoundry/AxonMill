"""Compare selected and full terminal queries, including the prefix cache and subsequent logits."""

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
def compare(package, panel):
    name = "_axon_query_test"
    module = ModuleType(name)
    module.__path__ = [str(package.resolve())]
    sys.modules[name] = module
    worker = importlib.import_module(name + ".model").Worker(dict(root=package, plan=dict(context=4096)))
    binding = importlib.import_module(name + ".last_query")
    attend_one = binding.attend_one
    calls = []
    def observed(q, k, v, mask, scale):
        calls.append((q.size(0), k.size(2)))
        return attend_one(q, k, v, mask, scale)
    binding.attend_one = observed
    eligible = [r for r in map(json.loads, panel.read_text().splitlines()) if len(r["input_ids"]) > 1034]
    measurements = []
    for width in (63, 64, 297, 1024):
        for b in (1, 4):
            for dense in ((True, False) if b == 4 else (True,)):
                rows = [r["input_ids"][:width - (0 if dense else i * 3)] for i, r in enumerate(eligible[:b])]
                request = worker.open("rsi-generate", dict(input_ids=rows, output_tokens=6))
                ids = torch.tensor([-1], device="cuda")
                mask = request.mask
                logits, caches = [], []
                count = len(calls)
                for selector in (ids, 1):
                    out = worker.model(input_ids=request.ids, attention_mask=mask, use_cache=True,
                                       logits_to_keep=selector)
                    logits.append(out.logits[:, -1].float())
                    caches.append(out.past_key_values)
                activated = len(calls) - count
                if activated != int(width >= 64):
                    raise ValueError(f"unexpected fast path call count for {(b,width,dense)}: {activated}")
                a, z = [c.layers[-1] for c in caches]
                kv_equal = torch.equal(a.keys, z.keys) and torch.equal(a.values, z.values)
                if not kv_equal:
                    raise ValueError("selective terminal query changed the prefix KV entries")
                def kl(results):
                    p, q = (x.double().log_softmax(-1) for x in results)
                    return (p.exp() * (p - q)).sum(-1).tolist()
                first = kl(logits)
                cached = []
                for step in range(5):
                    token = torch.tensor([[r["input_ids"][width+step]] for r in eligible[:b]],device="cuda")
                    if mask is not None:
                        mask = torch.cat((mask, torch.ones_like(mask[:, :1])), 1)
                    values = [worker.model(input_ids=token, attention_mask=mask, past_key_values=c,
                              use_cache=True, logits_to_keep=1).logits[:, -1].float() for c in caches]
                    cached.extend(kl(values))
                measurements.append(dict(batch=b, width=width, dense=dense, prefix_kv_equal=kv_equal,
                                         fast_calls=activated, first_kl=first, cached_kl=cached))
    return dict(cases=measurements, panel_sha256=digest(panel), package=package_hashes(package))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("package","panel","output"):
        parser.add_argument(k,type=Path)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    result = compare(args.package,args.panel)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(len(result["cases"]), "cache comparisons")
