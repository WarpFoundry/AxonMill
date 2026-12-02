"""Check fused and fallback prefills against their parent through cache export and decode."""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from axonmill.package import package_hashes
from axonmill.source import digest
from .batch_prefix_parity import divergences
from .exact_bank import load_worker


def cache_tensors(cache):
    for layer in cache.layers:
        fields = ("conv_states", "recurrent_states") if hasattr(layer, "conv_states") else ("keys", "values")
        for field in fields:
            yield getattr(layer, field)


@torch.inference_mode()
def replay(run, parent, candidate, operator="prefill_rotary"):
    left, right = (load_worker(p, name) for p, name in ((parent, "parent"), (candidate, "rotary")))
    counts = Counter()
    for module in right.model.modules():
        op = getattr(module, operator, None)
        if op is not None:
            def count(fn, route):
                def wrapped(*args):
                    counts[route] += 1
                    return fn(*args)
                return wrapped
            if operator == "prefill_rotary":
                op.eager = count(op.eager, "eager")
                op.graph = count(op.graph, "graph")
            else:
                def observe_encode(fn):
                    def wrapped(y, gate, out, inverse=None):
                        counts["packed" if inverse is not None else "dense"] += 1
                        return fn(y, gate, out, inverse)
                    return wrapped
                op.encode = observe_encode(op.encode)
    results = []
    panels = {}
    for split, width in (("short", 302), ("long", 1024), ("short", 100)):
        # Pull complete episodes so the eight continuation tokens are genuine.
        file = run / "fidelity-panels" / "confirm-agent.jsonl"
        panels[file.name] = digest(file)
        rows = [r for r in map(json.loads, file.read_text().splitlines()) if len(r["input_ids"]) >= width + 8]
        for batch in (1, 4):
            selected = rows[:batch]
            lengths = [width - i * 3 for i in range(batch)]
            payload = dict(input_ids=[r["input_ids"][:n] for r,n in zip(selected,lengths,strict=True)],
                           output_tokens=9)
            inputs = left.open("rsi-generate", payload)
            opts = dict(use_cache=True, logits_to_keep=1)
            before = counts.copy()
            outputs = [w.model(input_ids=inputs.ids, attention_mask=inputs.mask, **opts) for w in (left,right)]
            routes = dict(counts-before)
            if bool(routes) != (width >= 256):
                raise ValueError(f"unexpected {operator} dispatch on {width}/b{batch}: {routes}")
            a,b = outputs
            p, q = list(cache_tensors(a.past_key_values)), list(cache_tensors(b.past_key_values))
            differing = sum(not torch.equal(x,y) for x,y in zip(p,q,strict=True))
            peak = max(((x.float()-y.float()).norm()/x.float().norm().clamp_min(1e-9)).item()
                       for x,y in zip(p,q,strict=True))
            snapshots = [t.clone() for t in q]
            right.model(input_ids=inputs.ids.roll(19,1), attention_mask=inputs.mask, **opts)
            if any(not torch.equal(old,new) for old,new in zip(snapshots,q,strict=True)):
                raise ValueError("replaying a different request overwrote a live cache")
            differing_logits = [int((a.logits != b.logits).sum())]
            scores = [divergences(a.logits,b.logits)]
            mask = inputs.mask
            for i in range(8):
                token = torch.tensor([[r["input_ids"][n+i]] for r,n in zip(selected,lengths,strict=True)],
                                     device="cuda")
                if mask is not None:
                    mask = torch.cat((mask, torch.ones_like(mask[:,:1])),1)
                a,b = [w.model(input_ids=token, past_key_values=out.past_key_values, attention_mask=mask,
                               **opts) for w,out in ((left,a),(right,b))]
                scores.append(divergences(a.logits,b.logits))
                differing_logits.append(int((a.logits != b.logits).sum()))
            results.append(dict(bucket=split, width=width, batch=batch, lengths=lengths,
                                ids=[r["id"] for r in selected], routes=routes, cache_tensors=len(q),
                                differing_cache_tensors=differing, max_relative_cache_l2=peak, differing_logits=differing_logits, kl=scores))
            print(width, batch, routes, differing, peak, max(map(max,scores)), flush=True)
    return dict(packages={k:package_hashes(p) for k,p in (("parent",parent),("candidate",candidate))},
                panels=panels, independent_cache_ownership=True, cases=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("run","parent","candidate","output"):
        p.add_argument(key,type=Path)
    p.add_argument("--operator", choices=("prefill_rotary", "prefill_output"), default="prefill_rotary")
    a = p.parse_args()
    result = replay(a.run, a.parent, a.candidate, a.operator)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if a.operator == "prefill_output" and any(
            c["differing_cache_tensors"] or any(c["differing_logits"]) for c in result["cases"]):
        raise ValueError("attention output fusion changed cache values or logits")
