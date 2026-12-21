"""Audit the raw top-eight scores for every disagreement on a frozen choice panel."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from .choice_quality import score, validate
from .score_differences import eager_logits, eager_model, margin


def diagnose(labels, raw, trace):
    if trace["answers_sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("different answer report")
    report = json.loads(raw)
    validate(labels, report)
    outputs = report["answers"]
    quality = score(labels, outputs)
    indices = [i for i, tokens in enumerate(zip(*outputs.values(), strict=True)) if len(set(tokens)) > 1]
    if [row["index"] for row in trace["rows"]] != indices:
        raise ValueError("missing or reordered disagreements")
    results = []
    for i, row in zip(indices, trace["rows"], strict=True):
        label = labels["rows"][i]
        gold = labels["letters"][label["answer"]]
        if (type(row["index"]) is not int or type(row["length"]) is not int
                or not 0 < row["length"] < report["capacity"]):
            raise ValueError("invalid diagnostic index or length")
        item = dict(id=label["id"], subject=label["subject"], length=row["length"], gold=gold,
                    native_scores_equal=row["plain"] == row["fused"])
        for name, rival in (("plain", "vllm"), ("fused", "vllm"), ("vllm", "fused")):
            ranked = row[name]
            if len(ranked) != 8:
                raise ValueError("expected eight scores")
            item[name] = margin(ranked, outputs[name][i], outputs[rival][i])
            item[name]["correct"] = outputs[name][i] == gold
        results.append(item)
    differences = [r for r in results if r["fused"]["winner"] != r["vllm"]["winner"]]
    return dict(questions=quality["questions"], changes=quality["changes_from"]["vllm"],
                disagreements=len(differences),
                tied_leaders={name: sum(r[name]["lead"] == 0 for r in differences)
                              for name in ("fused", "vllm")},
                changed_native_scores=sum(not r["native_scores_equal"] for r in results), rows=results)


def replay(source, panel, labels, answers, report):
    raw = panel.read_bytes()
    if hashlib.sha256(raw).hexdigest() != labels["prefix"]:
        raise ValueError("different prompt panel")
    rows = json.loads(raw)["rows"]
    prompts = {r["id"]: r.pop("tokens") for r in rows}
    if rows != labels["rows"]:
        raise ValueError("different question labels")
    model = eager_model(source, answers["identities"]["fused"], report)
    for row in report["rows"]:
        prompt = prompts[row["id"]]
        if len(prompt) != row["length"]:
            raise ValueError("different diagnostic length")
        scores = eager_logits(model, prompt)
        row["torch"] = dict(winner=int(scores.argmax()), best=float(scores.max()),
                            fused_score=float(scores[row["fused"]["winner"]]),
                            vllm_score=float(scores[row["vllm"]["winner"]]))
    report["control"]["matches"] = {name: sum(r["torch"]["winner"] == r[name]["winner"]
                                               for r in report["rows"]) for name in ("fused", "vllm")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("labels", "answers", "scores"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--control", nargs=2, type=Path, metavar=("CHECKPOINT", "PANEL"))
    args = parser.parse_args()
    with gzip.open(args.labels) as f:
        labels = json.load(f)
    raw = args.answers.read_bytes()
    result = diagnose(labels, raw, json.loads(args.scores.read_bytes()))
    if args.control:
        replay(*args.control, labels, json.loads(raw), result)
    print(json.dumps(result, indent=2, allow_nan=False))
