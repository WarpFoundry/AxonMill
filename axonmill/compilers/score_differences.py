"""Diagnose first greedy divergences without comparing different histories."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path


def margin(scores, chosen, other):
    if (len(scores) < 2 or len(dict(scores)) != len(scores)
            or any(type(i) is not int or i < 0 or type(x) not in (float, int) or not math.isfinite(x)
                   for i, x in scores)
            or scores != sorted(scores, key=lambda p: (-p[1], p[0]))):
        raise ValueError("invalid ranked raw scores")
    if scores[0][0] != chosen:
        raise ValueError("greedy output disagrees with score order or first-ID tie break")
    values = dict(scores)
    return dict(winner=chosen, lead=scores[0][1]-scores[1][1],
                rival_gap=values[chosen]-values[other] if other in values else None)


def compare(reference, trace):
    if hashlib.sha256(reference).hexdigest() != trace["reference_sha256"]:
        raise ValueError("different baseline bytes")
    data = json.loads(reference)
    if (trace["prompts_sha256"] != data["prompts_sha256"] or
            any(trace["identity"].get(k) != v for k, v in data["identity"].items() if k != "worker_sha256")):
        raise ValueError("different inputs or model")
    runs = data["runs"]
    if [r["engine"] for r in runs] != ["muxrt", "vllm", "vllm", "muxrt"]:
        raise ValueError("expected ABBA comparison")
    diffs = []
    for a, b, c, d in zip(*(r["samples"] for r in runs), strict=True):
        if (any((r["case"], r["length"]) != (a["case"], a["length"])
                or len(r["ids"]) != data["generated"] for r in (a, b, c, d))
                or a["ids"] != d["ids"] or b["ids"] != c["ids"]):
            raise ValueError("unstable or unaligned generation")
        if a["ids"] != b["ids"]:
            diffs.append((a, b))
    results = []
    for (a, b), row in zip(diffs, trace["rows"], strict=True):
        x, y = a["ids"], b["ids"]
        step = next(i for i, pair in enumerate(zip(x, y)) if pair[0] != pair[1])
        if (row["case"] != a["case"] or row["length"] != a["length"] or step != row["step"]
                or row["prefix"] != x[:step] or row["muxrt"]["ids"] != x or row["vllm"]["ids"] != y):
            raise ValueError("score trace must reproduce the first divergence")
        m = margin(row["muxrt"]["scores"], x[step], y[step])
        v = margin(row["vllm"]["scores"], y[step], x[step])
        results.append(dict(case=a["case"], length=a["length"], step=step, muxrt=m, vllm=v))
    if [r["case"] for r in results] != data["mismatched_cases"]:
        raise ValueError("mismatched case list")
    return dict(cases=len(runs[0]["samples"]), differences=results,
                tied_leaders=sum(min(r["muxrt"]["lead"], r["vllm"]["lead"]) == 0 for r in results))


def eager_model(source, package, report, *, attention="eager"):
    """Full-prefix, uncached Transformers control. Only run on the audited checkpoint."""
    import torch
    import transformers

    if __package__:
        from .check_weights import checkpoint_tensors, digest
    else:
        # Direct -I invocation omits the script directory from sys.path.
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        try:
            from check_weights import checkpoint_tensors, digest
        finally:
            sys.path.pop(0)
    with checkpoint_tensors(source) as (_, identity):
        if (identity != package["checkpoint_sha256"]
                or digest(source/"config.json") != package["config_sha256"]):
            raise ValueError("different checkpoint")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    model = transformers.AutoModelForCausalLM.from_pretrained(
        source, local_files_only=True, dtype=torch.bfloat16, attn_implementation=attention).eval().cuda()
    report["control"] = dict(torch=str(torch.__version__), transformers=transformers.__version__,
                             gpu=torch.cuda.get_device_name(), attention=attention, cache=False, dtype="bf16")
    return model


def eager_logits(model, prompt):
    import torch

    with torch.inference_mode():
        tokens = torch.tensor([prompt], device="cuda")
        scores = model(tokens, use_cache=False).logits[0, -1].float()
        if not scores.isfinite().all():
            raise ValueError("nonfinite checkpoint output")
        return scores


def diagnostic_cases(source, data):
    vocab = json.loads((source/"config.json").read_text())["vocab_size"]
    lengths = list(dict.fromkeys(s["length"] for s in data["runs"][0]["samples"]))
    rng = random.Random(data["seed"])
    cases = [(n, [rng.randrange(3, vocab) for _ in range(n)]) for _ in range(10) for n in lengths]
    if hashlib.sha256(json.dumps(cases).encode()).hexdigest() != data["prompts_sha256"]:
        raise ValueError("cannot reproduce diagnostic panel")
    return cases


def replay(source, data, trace, report):
    cases = diagnostic_cases(source, data)
    model = eager_model(source, data["identity"], report)
    for row, result in zip(trace["rows"], report["differences"], strict=True):
        n, prompt = cases[row["case"]]
        if n != row["length"]:
            raise ValueError("prompt length mismatch")
        scores = eager_logits(model, prompt+row["prefix"])
        x, y = result["muxrt"]["winner"], result["vllm"]["winner"]
        result["torch"] = dict(winner=int(scores.argmax()), muxrt_score=float(scores[x]),
                               vllm_score=float(scores[y]), best=float(scores.max()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--source", type=Path, help="also replay the audited local BF16 checkpoint on CUDA")
    args = parser.parse_args()
    reference, trace = args.reference.read_bytes(), json.loads(args.trace.read_text())
    report = compare(reference, trace)
    if args.source:
        replay(args.source, json.loads(reference), trace, report)
    print(json.dumps(report, indent=2))
