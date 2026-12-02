"""Serial worker-level prefill, decode and exact BF16 fidelity for the 4B transfer pilot."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from axonmill.family_transfer import checkpoint_plan

from ..exact_bank import load_worker


def speed(worker, panels):
    result = {}
    for bucket, records in panels.items():
        for b in (1, 4):
            groups = [records[i : i + b] for i in range(0, len(records), b)]
            trials = []
            for repeat in range(4):
                prefill = decode = 0.0
                for rows in groups[:1] if repeat == 0 else groups:
                    payload = {
                        "input_ids": [r["input_ids"] for r in rows],
                        "output_tokens": 9,
                    }
                    state = worker.open("rsi-generate", payload)
                    while True:
                        reply = worker.step(state)
                        if "output" in reply:
                            break
                    v = reply["output"]
                    assert (
                        v["cached_input_tokens"] == [0] * b
                        and v["output_tokens"] == [9] * b
                    )
                    prefill += v["prefill_s"]
                    decode += v["decode_s"]
                if repeat:
                    trials.append({"prefill_s": prefill, "decode_s": decode})
            result[f"{bucket}/b{b}"] = {
                "trials": trials,
                "prefill_tok_s": 3
                * sum(len(r["input_ids"]) for r in records)
                / sum(t["prefill_s"] for t in trials),
                "decode_tok_s": 3
                * 8
                * len(records)
                / sum(t["decode_s"] for t in trials),
            }
            print(bucket, b, result[f"{bucket}/b{b}"], flush=True)
    return result


def hidden(worker, tokens):
    ids = torch.tensor([tokens], device="cuda")
    return worker.model.base_model(input_ids=ids, use_cache=False).last_hidden_state[0]


@torch.inference_mode()
def run(work, role, previous, output):
    start = perf_counter()
    data = json.loads((work / "inputs.json").read_text())
    checkpoint_plan(work / "packages/base/checkpoint")
    worker = load_worker(work / "packages/base", role)
    info = {}
    if role != "base":
        from .adapter import install

        info = install(worker, work, role, previous)
    torch.cuda.synchronize()
    receipt = {
        "role": role,
        "setup_s": perf_counter() - start,
        "bindings": info,
        "inputs": json.loads((work / "inputs-identity.json").read_text()),
        "benchmark": "AxonMill native worker, eight prompts per bucket, three timed passes, nine greedy tokens",
        "speed": speed(worker, data["speed"]),
    }
    output.write_text(json.dumps(receipt, indent=2))
    bank = data["banks"]
    body = worker.model.model.language_model
    cache = work / "teacher"
    cache.mkdir(exist_ok=True)
    if role == "base":
        hooks = []
        captures = {}

        def observe(key):
            def take(module, args):
                x = args[0][0]
                ix = torch.linspace(
                    0, len(x) - 1, min(24, len(x)), device=x.device
                ).long()
                captures.setdefault(key, []).append(x[ix].cpu())

            return take

        for i, block in enumerate(body.layers):
            hooks.append(
                block.mlp.gate_proj.register_forward_pre_hook(observe(f"mlp-{i}"))
            )
            if hasattr(block, "linear_attn"):
                hooks.append(
                    block.linear_attn.in_proj_qkv.register_forward_pre_hook(
                        observe(f"gdn-{i}")
                    )
                )
        for name in ("fit-flat", "fit-agent"):
            captures.clear()
            for j, row in enumerate(bank[name]):
                h = hidden(worker, row["input_ids"][:1024])
                ix = torch.linspace(
                    0, len(h) - 1, min(96, len(h)), device=h.device
                ).long()
                torch.save(h[ix].cpu(), cache / f"{name}-{j}.pt")
            torch.save(
                {k: torch.cat(v) for k, v in captures.items()},
                cache / f"projections-{name}.pt",
            )
        for hook in hooks:
            hook.remove()
    scores = {}
    for name in ("eval-flat", "eval-agent"):
        items = []
        for j, row in enumerate(bank[name]):
            h = hidden(worker, row["input_ids"])
            file = cache / f"{name}-{j}.pt"
            if role == "base":
                torch.save(h.cpu(), file)
                continue
            target = torch.load(file, map_location="cpu", weights_only=True)
            vals = []
            head = worker.model.get_output_embeddings()
            for i in range(0, len(h), 32):
                a = (
                    F.linear(target[i : i + 32].cuda(), head.weight)
                    .float()
                    .log_softmax(-1)
                )
                x = h[i : i + 32]
                correction = getattr(worker, "alignment", None)
                if correction is not None:
                    down, up = correction
                    x = (x.float() + (x.float() @ down) @ up).to(x.dtype)
                q = F.linear(x, head.weight).float().log_softmax(-1)
                vals.append((a.exp() * (a - q)).sum(-1, dtype=torch.float64))
            items.append(
                {
                    "id": row["id"],
                    "positions": len(h),
                    "kl": torch.cat(vals).mean().item(),
                }
            )
        if items:
            scores[name] = {
                "mean": sum(x["kl"] for x in items) / len(items),
                "records": items,
            }
    receipt.update(
        scores=scores,
        total_s=perf_counter() - start,
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    output.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("role", choices=["base", "rotary", "folded"])
    p.add_argument("previous", type=Path)
    p.add_argument("output", type=Path)
    run(**vars(p.parse_args()))
