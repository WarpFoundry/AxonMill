"""Check a BF16 rewrite on frozen single-token labels, including paired answer changes."""
import argparse
import gzip
import json
from pathlib import Path


def validate(labels, report):
    if (report["panel_sha256"] != labels["prefix"] or report["tokenizer_sha256"] != labels["tokenizer"]
            or report["orders"] != ["forward", "reverse"]):
        raise ValueError("different panel, tokenizer or missing reverse run")
    base, fused = (report["identities"][k] for k in ("plain", "fused"))
    if (not base["verified_parameters"] or base["graph_sha256"] == fused["graph_sha256"]
            or any(base[k] != fused[k] for k in ("weights_sha256", "checkpoint_sha256", "config_sha256",
                                                 "worker_sha256", "verified_parameters", "prefill_rows"))):
        raise ValueError("unmatched source, worker or graph variant")
    cfg = report["reference"]["runtime"]
    policy = dict(dtype="torch.bfloat16", kv_dtype="torch.bfloat16", head_dtype="torch.bfloat16",
                  max_len=report["capacity"], max_tokens=1, temperature=0, ignore_eos=True, prefix=False,
                  sequences=1, tp=1, pp=1, dp=1, speculative=False, quantization=None)
    if (any(k not in cfg or cfg[k] != v for k, v in policy.items())
            or cfg["reduction"]["bf16_reduced"] is not False):
        raise ValueError("reference generation policy mismatch")


def score(labels, answers):
    rows, letters = labels["rows"], labels["letters"]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("empty or duplicate questions")
    if set(answers) != {"plain", "fused", "vllm"} or any(
            len(v) != len(rows) or any(type(t) is not int or t < 0 for t in v) for v in answers.values()):
        raise ValueError("missing or invalid predictions")
    if (set(letters) != set("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(letters)]) or
            len(set(letters.values())) != len(letters) or
            any(type(t) is not int or t < 0 for t in letters.values())):
        raise ValueError("invalid answer vocabulary")
    vocab = [letters[k] for k in sorted(letters)]
    totals = {k: dict(correct=0, invalid=0) for k in answers}
    subjects = {}
    changes = {k: dict(lost=[], gained=[], other=[]) for k in ("plain", "vllm")}
    for i, row in enumerate(rows):
        n = row["choices"]
        if (type(n) is not int or not 2 <= n <= len(vocab)
                or letters.get(row["answer"]) not in vocab[:n]):
            raise ValueError("invalid choice count or answer")
        group = subjects.setdefault(row["subject"], dict(count=0, **dict.fromkeys(answers, 0)))
        group["count"] += 1
        gold = letters[row["answer"]]
        for name, tokens in answers.items():
            totals[name]["correct"] += tokens[i] == gold
            totals[name]["invalid"] += tokens[i] not in vocab[:n]
            group[name] += tokens[i] == gold
        for name, diff in changes.items():
            old, new = answers[name][i], answers["fused"][i]
            if old != new:
                diff["lost" if old == gold else "gained" if new == gold else "other"].append(row["id"])
    return dict(questions=len(rows), totals=totals, correct_by_subject=subjects, changes_from=changes,
                fusion_ids_equal=answers["plain"] == answers["fused"],
                no_score_drop_vs_vllm=totals["fused"]["correct"] >= totals["vllm"]["correct"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--require-parity", action="store_true",
                        help="require exact fusion IDs and no aggregate score drop against vLLM")
    args = parser.parse_args()
    with gzip.open(args.labels, "rt") as f:
        labels = json.load(f)
    report = json.loads(args.report.read_bytes())
    validate(labels, report)
    result = score(labels, report["answers"])
    print(json.dumps(result, indent=2))
    if args.require_parity and not (result["fusion_ids_equal"] and result["no_score_drop_vs_vllm"]):
        raise SystemExit(1)
