"""Replay every position of a sealed confirmation bank with ungrouped forward KL."""

import argparse
import importlib
import inspect
from itertools import count
import json
import sys
import time
from pathlib import Path
from types import ModuleType

import torch

from axonmill.campaign import entries
from axonmill.package import package_hashes
from axonmill.runtime.bank_worker import BankWorker
from axonmill.source import digest


_worker_names = count()


def load_worker(path, side):
    # Worker code and lazy operator imports must remain tied to this installation
    # even when another comparison in the same interpreter reuses the role name.
    name = f"_axonmill_exact_bank_{side}_{next(_worker_names)}"
    module = ModuleType(name)
    module.__path__ = [str(path.resolve())]
    sys.modules[name] = module
    return importlib.import_module(name + ".model").Worker(
        dict(root=path, plan=dict(context=262144))
    )


def waves(reference, files, budget):
    # The paired campaign's receipt preserves actual processing order, including priority rows.
    index = {rid: (bank, offset, n) for n, bank, offset, rid in entries(files)}
    if len(index) != len(reference) or set(index) != {r["id"] for r in reference}:
        raise ValueError("confirmation panel coverage differs from the paired campaign")
    wave, width = [], 0
    for r in reference:
        bank, offset, length = index[r["id"]]
        if bank != r["bank"] or length != r["positions"]:
            raise ValueError("reference row mismatch")
        if wave and (len(wave) == 32 or max(width, length) * (len(wave) + 1) > budget):
            yield wave
            wave, width = [], 0
        with files[bank].open("rb") as stream:
            stream.seek(offset)
            row = json.loads(stream.readline())
        wave.append((r, row["input_ids"]))
        width = max(width, length)
    if wave:
        yield wave


def score_tile(teacher, candidate):
    # Match the native head dtype before promoting logits for normalization.
    p, q = (v.float().log_softmax(-1) for v in (teacher, candidate))
    prob = p.exp()
    exact = (prob * (p - q)).sum(-1, dtype=torch.float64)
    # Use direct logsumexp for the residual mass even when the top tokens carry almost all of it.
    ix = p.topk(127).indices
    pt, qt = (v.gather(-1, ix) for v in (p, q))
    tp, tq = (v.scatter_(-1, ix, -torch.inf).logsumexp(-1) for v in (p, q))
    grouped = (pt.exp() * (pt - qt)).sum(-1, dtype=torch.float64) + tp.exp() * (tp - tq)
    return torch.stack((exact, grouped), -1)


@torch.inference_mode()
def measure(run, candidate_id, quality_dir=None):
    start = time.monotonic()
    prior = quality_dir or run / "independent-quality"
    stamp = json.loads((prior / "identity.json").read_text())
    if stamp["worker"] != digest(inspect.getfile(BankWorker)):
        raise ValueError("reference campaign used a different bank worker")
    files = {b: run / "fidelity-panels" / f"confirm-{b}.jsonl" for b in stamp["files"]}
    packages = {s: run / "packages" / k for s, k in (("base", "base"), ("candidate", candidate_id))}
    if stamp["packages"] != {s: package_hashes(p) for s, p in packages.items()} or stamp["files"] != {
        b: digest(p) for b, p in files.items()
    }:
        raise ValueError("sealed weights or confirmation inputs changed")
    reference = [json.loads(line) for line in (prior / "scores.jsonl").read_text().splitlines()]
    workers = [load_worker(path, side) for side, path in packages.items()]
    vocab = workers[0].model.get_output_embeddings().weight.shape[0]
    if workers[0].vocab != workers[1].vocab:
        raise ValueError("model vocabularies differ")
    scores = []
    for wave in waves(reference, files, stamp["token_budget"]):
        rows = [row for _, row in wave]
        streams = [BankWorker.logit_blocks(w, rows) for w in workers]
        values = []
        for a, b in zip(*streams, strict=True):
            if a.shape != b.shape or a.shape[-1] != vocab:
                raise ValueError("logit shapes differ")
            values.append(score_tile(a, b))
        values = torch.cat(values).cpu()
        if not values.isfinite().all() or values.min() < -2e-5 or (values[:, 1] - values[:, 0]).max() > 2e-5:
            raise ValueError("invalid KL or grouped KL exceeds the full distribution")
        for (r, _), pair in zip(wave, values.clamp_min_(0).split(list(map(len, rows))), strict=True):
            exact, grouped = pair.mean(0).tolist()
            scores.append(dict(id=r["id"], bank=r["bank"], positions=r["positions"],
                               exact=exact, grouped=grouped, paired_grouped=r["kl"]))
    banks = {}
    for bank in files:
        records = [r for r in scores if r["bank"] == bank]
        banks[bank] = dict(records=len(records), positions=sum(r["positions"] for r in records),
                           mean_exact=sum(r["exact"] for r in records) / len(records),
                           mean_grouped=sum(r["grouped"] for r in records) / len(records),
                           over_half=sum(r["exact"] > .5 for r in records),
                           max_grouped_replay_delta=max(abs(r["grouped"] - r["paired_grouped"]) for r in records))
    return dict(method="Uncached teacher-forced causal logits, every vocabulary entry at every real position",
                packages=stamp["packages"], files=stamp["files"], vocab=vocab, banks=banks, scores=scores,
                seconds=time.monotonic() - start, device=torch.cuda.get_device_name())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("candidate")
    parser.add_argument("output", type=Path)
    parser.add_argument("--quality-dir", type=Path, help="paired confirmation checkpoint for this candidate")
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    report = measure(args.run, args.candidate, args.quality_dir)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["banks"], indent=2))
