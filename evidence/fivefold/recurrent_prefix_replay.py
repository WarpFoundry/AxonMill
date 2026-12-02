"""Replay singleton generation across dirty graph tails and score every vocabulary entry."""

import argparse
import gc
import json
from pathlib import Path

import torch

from axonmill.package import package_hashes
from axonmill.source import digest
from .exact_bank import load_worker
from .text_prefix_parity import kl


def generation(worker, tokens, width, dirty, check_ownership):
    ids = tokens[:, :width]
    opts = dict(use_cache=True, logits_to_keep=1)
    result = worker.model(input_ids=ids, **opts)
    first = result.logits.detach().cpu()
    if check_ownership:
        snapshots = []
        for layer in result.past_key_values.layers:
            for field in ("conv_states", "recurrent_states", "keys", "values"):
                tensor = getattr(layer, field, None)
                if torch.is_tensor(tensor):
                    snapshots.append((tensor, tensor.clone()))
        if not snapshots:
            raise ValueError("no request states were exported")
        worker.model(input_ids=dirty, **opts)
        if any(not torch.equal(v, before) for v, before in snapshots):
            raise ValueError("a concurrent request overwrote the exported cache")
        check = worker.model(input_ids=ids, **opts)
        if not torch.equal(first, check.logits.cpu()):
            raise ValueError("replaying the same live prefix with a dirty tail changed its logits")
        for left, right in zip(result.past_key_values.layers, check.past_key_values.layers, strict=True):
            for field in ("conv_states", "recurrent_states", "keys", "values"):
                tensor = getattr(left, field, None)
                if torch.is_tensor(tensor) and not torch.equal(tensor, getattr(right, field)):
                    raise ValueError(f"dirty graph tail changed the retained {field} at width {width}")
    scores = [first]
    for i in range(8):
        result = worker.model(input_ids=tokens[:, width+i:width+i+1],
                              past_key_values=result.past_key_values, **opts)
        scores.append(result.logits.detach().cpu())
    return scores


@torch.inference_mode()
def check(run, parent, candidate):
    panels, cases = {}, []
    for bank in ("flat", "agent"):
        panel = run / "fidelity-panels" / f"confirm-{bank}.jsonl"
        panels[bank] = digest(panel)
        rows = [r for r in map(json.loads, panel.read_text().splitlines()) if len(r["input_ids"]) >= 1032]
        for i, width in enumerate((297, 301, 320, 769, 1023, 1024)):
            cases.append((bank, width, rows[i], rows[i+1]))
    packages = dict(base=run/"packages/base", parent=parent, candidate=candidate)
    all_scores = {}
    for role, package in packages.items():
        worker = load_worker(package, "recurrent_replay_" + role)
        scores = []
        if role == "candidate":
            plans = worker.model.model.language_model._axon_recurrence_plans
            if set(plans) != {320, 1024}:
                raise ValueError("expected both measured capacities")
            calls = []
            def count(fn, cap):
                def counted(*args):
                    calls.append(cap)
                    return fn(*args)
                return counted
            for cap, fn in plans.items():
                plans[cap] = count(fn, cap)
        for bank, width, row, other in cases:
            cap = 320 if width <= 320 else 1024
            tokens = torch.tensor([row["input_ids"][:width+8]], device="cuda")
            dirty = torch.tensor([other["input_ids"][:cap]], device="cuda")
            scores.append(generation(worker, tokens, width, dirty, role == "candidate"))
        if role == "candidate" and set(calls) != set(plans):
            raise ValueError("both graph capacities must execute the installed recurrence")
        all_scores[role] = scores
        del worker
        gc.collect()
        torch.cuda.empty_cache()
    data = []
    for i,(bank,width,row,other) in enumerate(cases):
        case = dict(bank=bank, width=width, id=row["id"], interfering_id=other["id"])
        for key,left,right in (("parent_to_candidate","parent","candidate"),
                               ("bf16_to_candidate","base","candidate"),("bf16_to_parent","base","parent")):
            case[key] = [kl([a,b]) for a,b in zip(all_scores[left][i],all_scores[right][i],strict=True)]
        data.append(case)
    return dict(panels=panels, packages={k:package_hashes(v) for k,v in packages.items()},
                cases=data, captured_widths=sorted(set(calls)), dirty_tail_exact=True,
                request_cache_ownership_verified=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("run","parent","candidate","output"):
        p.add_argument(key,type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(check(a.run,a.parent,a.candidate),indent=2,allow_nan=False)+"\n")
