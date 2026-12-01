"""Compare precision assignments on actual short batched prefills and cached tokens."""

import argparse
import importlib
import json
from pathlib import Path
from statistics import median

import torch

from axonmill.package import package_hashes
from axonmill.source import digest

from .batch_prefix_parity import divergences
from .exact_bank import load_worker


def assignments(worker):
    bindings = [s for s in worker.recipe["bindings"] if s["module"] == "svd_gate"]
    mlp, gdn = sorted(bindings, key=lambda s: s.get("projection") == "gdn-input-pair")
    pair = importlib.import_module(
        type(worker).__module__.rsplit(".", 1)[0] + ".gdn_prefill_precision"
    ).input_pair
    entries = []
    for stage, attr in ((mlp, "forward"), (gdn, "prefill_input_pair")):
        branch = []
        for name in stage["names"]:
            layer = worker.model.get_submodule(name)
            native = (
                type(layer).forward.__get__(layer)
                if attr == "forward"
                else lambda x, layer=layer: pair(layer, x)
            )
            branch.append((layer, attr, getattr(layer, attr), native))
        entries.append(branch)

    def select(counts):
        for count, branch in zip(counts, entries, strict=True):
            for i, (layer, attr, fp4, fp8) in enumerate(branch):
                setattr(layer, attr, fp4 if i < count else fp8)

    return select


@torch.inference_mode()
def study(run, candidate):
    parent = run / "packages" / candidate
    workers = {
        key: load_worker(path, "mix_" + key)
        for key, path in (("base", run / "packages/base"), ("candidate", parent))
    }
    select = assignments(workers["candidate"])
    configs = [(18, 15), (0, 0), (6, 6), (18, 0), (0, 15), (6, 15), (18, 6)]
    src = {split: run / "panels" / (split + "-short.jsonl") for split in ("search", "confirm")}
    results = {}
    for split, path in src.items():
        rows = [json.loads(line) for line in path.read_text().splitlines()][:4]
        payload = dict(input_ids=[r["input_ids"] for r in rows], output_tokens=9)
        states = {key: w.open("rsi-generate", payload) for key, w in workers.items()}
        if states["base"].ids.size(1) * 4 >= 3072:
            raise ValueError("selection probe expects an untiled prefill")

        teacher_tokens = []

        def outputs(key):
            worker, state = workers[key], states[key]
            resp = worker.model(
                input_ids=state.ids, attention_mask=state.mask, use_cache=True, **worker.last_logits
            )
            logits = [resp.logits]
            mask = state.mask
            for i in range(8):
                if key == "base":
                    teacher_tokens.append(resp.logits[:, -1].argmax(-1, keepdim=True))
                ids = teacher_tokens[i]
                mask = torch.cat((mask, torch.ones_like(mask[:, :1])), 1)
                resp = worker.model(
                    input_ids=ids,
                    attention_mask=mask,
                    past_key_values=resp.past_key_values,
                    use_cache=True,
                    **worker.last_logits,
                )
                logits.append(resp.logits)
            return logits

        ref = outputs("base")
        checks = {}
        for counts in configs:
            select(counts)
            checks[str(counts)] = [divergences(l, r) for l, r in zip(ref, outputs("candidate"), strict=True)]
        timings = {str(c): [] for c in ["base", *configs]}
        for repeat in range(11):
            order = ["base", *configs]
            if repeat % 2:
                order.reverse()
            for tag in order:
                key = "base" if tag == "base" else "candidate"
                if key == "candidate":
                    select(tag)
                worker = workers[key]
                state = worker.open("rsi-generate", payload)
                worker.step(state)
                if repeat >= 2:
                    timings[str(tag)].append(state.prefill * 1000)
        ms = {k: median(v) for k, v in timings.items()}
        print(split, ms, flush=True)
        results[split] = dict(
            ms=timings,
            median_ms=ms,
            kl=checks,
            ids=[r["id"] for r in rows],
            lengths=states["base"].lengths,
            panel=digest(path),
            teacher_tokens=torch.cat(teacher_tokens, 1).tolist(),
        )
    return dict(package=package_hashes(parent), configs=configs, results=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("candidate")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(study(a.run, a.candidate), indent=2, allow_nan=False) + "\n")
