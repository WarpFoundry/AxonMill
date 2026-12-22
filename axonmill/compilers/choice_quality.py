"""Check a BF16 rewrite on frozen single-token labels, including paired answer changes."""
import argparse
import gzip
import json
import re
from pathlib import Path


def native_pair(report):
    if "comparison" not in report:
        return "plain", "fused"
    if report["comparison"] != "frontends-v1":
        raise ValueError("unknown comparison")
    return "onnx", "pt2"


def reference_engine(report):
    engine = report.get("reference_engine", "vllm")
    if engine not in ("vllm", "sglang"):
        raise ValueError("unknown reference engine")
    return engine


def validate(labels, report):
    if (report["panel_sha256"] != labels["prefix"] or report["tokenizer_sha256"] != labels["tokenizer"]
            or report["orders"] != ["forward", "reverse"]):
        raise ValueError("different panel, tokenizer or missing reverse run")
    names = native_pair(report)
    base, other = (report["identities"][k] for k in names)
    if names[0] == "onnx":
        if base != other or set(report["identities"]) != set(names) or not base["verified_parameters"]:
            raise ValueError("different frontend deployments")
        for key in ("sources", "mappings"):
            digests = report[key]
            if (set(digests) != set(names) or len(set(digests.values())) != 2 or
                    any(not re.fullmatch("[a-f0-9]{64}", value) for value in digests.values())):
                raise ValueError("invalid frontend evidence")
    elif (not base["verified_parameters"] or base["graph_sha256"] == other["graph_sha256"]
            or any(base[k] != other[k] for k in ("weights_sha256", "checkpoint_sha256", "config_sha256",
                                                 "worker_sha256", "verified_parameters", "prefill_rows"))):
        raise ValueError("unmatched source, worker or graph variant")
    cfg = report["reference"]["runtime"]
    policy = dict(dtype="torch.bfloat16", kv_dtype="torch.bfloat16", head_dtype="torch.bfloat16",
                  max_len=report["capacity"], max_tokens=1, temperature=0, ignore_eos=True, prefix=False,
                  sequences=1, speculative=False, quantization=None)
    if reference_engine(report) == "sglang":
        capacity = report["capacity"]
        policy.update(world_size=1, block_size=16, stream_interval=1, skip_tokenizer=True,
                      bf16_reduced=False, eager=False, capacity=((capacity+15)//16+2)*16)
        if (not cfg.get("attention") or cfg.get("tied_head_equal", True) is not True
                or any(type(cfg.get(k)) is not type(v) for k, v in policy.items())):
            raise ValueError("SGLang runtime mismatch")
    else:
        policy.update(tp=1, pp=1, dp=1)
    if (any(k not in cfg or cfg[k] != v for k, v in policy.items())
            or (reference_engine(report) == "vllm" and cfg["reduction"]["bf16_reduced"] is not False)):
        raise ValueError("reference generation policy mismatch")


def score(labels, answers, names=("plain", "fused"), reference="vllm"):
    control, candidate = names
    rows, letters = labels["rows"], labels["letters"]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("empty or duplicate questions")
    if set(answers) != {control, candidate, reference} or any(
            len(v) != len(rows) or any(type(t) is not int or t < 0 for t in v) for v in answers.values()):
        raise ValueError("missing or invalid predictions")
    if (set(letters) != set("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(letters)]) or
            len(set(letters.values())) != len(letters) or
            any(type(t) is not int or t < 0 for t in letters.values())):
        raise ValueError("invalid answer vocabulary")
    vocab = [letters[k] for k in sorted(letters)]
    totals = {k: dict(correct=0, invalid=0) for k in answers}
    subjects = {}
    changes = {k: dict(lost=[], gained=[], other=[]) for k in (control, reference)}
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
            old, new = answers[name][i], answers[candidate][i]
            if old != new:
                diff["lost" if old == gold else "gained" if new == gold else "other"].append(row["id"])
    result = dict(questions=len(rows), totals=totals, correct_by_subject=subjects, changes_from=changes)
    result["no_score_drop_vs_"+reference] = totals[candidate]["correct"] >= totals[reference]["correct"]
    result["frontend_ids_equal" if control == "onnx" else "fusion_ids_equal"] = answers[control] == answers[candidate]
    return result


def parity_failures(result, reference):
    parity = "frontend_ids_equal" if "frontend_ids_equal" in result else "fusion_ids_equal"
    failures = [k for k in (parity, "no_score_drop_vs_"+reference) if not result[k]]
    if result["changes_from"][reference]["lost"]:
        failures.append("lost_reference_answers")
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--require-parity", action="store_true",
                        help="require equal native IDs and retain every correct reference answer")
    args = parser.parse_args()
    with gzip.open(args.labels, "rt") as f:
        labels = json.load(f)
    report = json.loads(args.report.read_bytes())
    validate(labels, report)
    reference = reference_engine(report)
    result = score(labels, report["answers"], native_pair(report), reference)
    print(json.dumps(result, indent=2))
    if args.require_parity and parity_failures(result, reference):
        raise SystemExit(1)
