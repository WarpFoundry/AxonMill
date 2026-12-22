"""Compare original forward, captured blocks and recurrent candidates on identical prefixes."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import torch

from .chunk_scan import candidate
from .export_decoder import Forward


def digest(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def compare(before, after):
    if before.shape != after.shape or not (torch.isfinite(before).all() and torch.isfinite(after).all()):
        raise ValueError("invalid logits")
    left, right = before.argmax(-1), after.argmax(-1)
    changed = (left != right).nonzero().flatten().tolist()
    return dict(changed=changed, last_changed=bool(left[-1] != right[-1]),
                max_absolute=float((before.float()-after.float()).abs().max()))


@torch.no_grad()
def assess(model, prompts):
    groups = defaultdict(list)
    for index, prompt in enumerate(prompts):
        if not isinstance(prompt, list) or not prompt or not all(type(t) is int and
                0 <= t < model.config.vocab_size for t in prompt):
            raise ValueError("invalid token panel")
        groups[len(prompt)].append((index, prompt))
    if not groups:
        raise ValueError("empty token panel")
    source = Forward(model.eval())
    device = next(model.parameters()).device
    for length, rows in groups.items():
        ids = torch.tensor(rows[0][1], device=device)
        program = torch.export.export(source, (ids,))
        captured = program.module()
        proposal, regions = candidate(program)
        if not regions:
            raise ValueError(f"no supported blocked recurrence at length {length}")
        samples = []
        for index, prompt in rows:
            ids = torch.tensor(prompt, device=device)
            gold = source(ids)
            baseline = captured(ids)
            adjusted = proposal(ids)
            samples.append(dict(index=index, capture=compare(gold, baseline),
                                rewrite=compare(baseline, adjusted), combined=compare(gold, adjusted)))
        yield dict(length=length, nodes=len(list(captured.graph.nodes)),
                   proposed_nodes=len(list(proposal.graph.nodes)), regions=regions, samples=samples)
        del captured, program, proposal, gold, baseline, adjusted


def main():
    from transformers import AutoModelForCausalLM
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("prompts", type=Path)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(args.source, local_files_only=True,
                                                dtype=torch.bfloat16, attn_implementation="eager")
    model.to(args.device)
    records = []
    for result in assess(model, json.loads(args.prompts.read_bytes())):
        records.append(result)
        print(result["length"], len(result["regions"]), len(result["samples"]), flush=True)
    files = [args.source/"config.json", *sorted(args.source.glob("*.safetensors"))]
    payload = dict(torch=str(torch.__version__), device=args.device, panel_sha256=digest(args.prompts),
                   weights={p.name: digest(p) for p in files}, results=records)
    with args.output.open("x") as out:
        json.dump(payload, out, allow_nan=False, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
