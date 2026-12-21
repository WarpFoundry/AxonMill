"""Compare three greedy outputs only while all engines share a token history."""
import argparse
import hashlib
import json
from pathlib import Path

from .choice_quality import reference_engine
from .qualify_decoder import qualify_both
from .score_differences import diagnostic_cases, eager_logits, eager_model
from .select_regions import read_report


def first_difference(streams):
    prefix = []
    for values in zip(*streams.values(), strict=True):
        if len(set(values)) > 1:
            return dict(prefix=prefix, step=len(prefix), tokens=dict(zip(streams, values)))
        prefix.append(values[0])


def diagnose(labels, q, p, q2, p2):
    decision = qualify_both(labels, q, p, q2, p2)
    if q["answers"]["onnx"] != q["answers"]["pt2"]:
        raise ValueError("resolve frontend divergence first")
    peers = {reference_engine(a): (a, b) for a, b in ((q, p), (q2, p2))}
    choices, generations = [], []
    for i, row in enumerate(labels["rows"]):
        tokens = dict(muxrt=q["answers"]["pt2"][i])
        for name, (quality, _) in peers.items():
            tokens[name] = quality["answers"][name][i]
        if len(set(tokens.values())) > 1:
            gold = labels["letters"][row["answer"]]
            choices.append(dict(index=i, id=row["id"], gold=gold, tokens=tokens,
                                lost=sorted(k for k in peers if tokens[k] == gold != tokens["muxrt"])))
    for i, sample in enumerate(p["runs"][0]["samples"]):
        streams = dict(muxrt=sample["ids"])
        for name, (_, perf) in peers.items():
            streams[name] = perf["runs"][1]["samples"][i]["ids"]
        diff = first_difference(streams)
        if diff:
            generations.append(dict(case=sample["case"], length=sample["length"], **diff))
    return dict(qualification_passed=decision["passed"], choices=choices, generations=generations,
                questions=len(labels["rows"]), cases=len(p["runs"][0]["samples"]))


def verify_panel(raw, labels):
    if hashlib.sha256(raw).hexdigest() != labels["prefix"]:
        raise ValueError("different panel")
    rows = json.loads(raw)["rows"]
    for row, expected in zip(rows, labels["rows"], strict=True):
        if any(row[k] != v for k, v in expected.items()):
            raise ValueError("different labels or question order")
    return rows


def cached_logits(model, prompt, prefix):
    """Teacher-force the common suffix one token at a time using a fresh cache."""
    import torch

    with torch.inference_mode():
        output = model(torch.tensor([prompt], device="cuda"), use_cache=True)
        for token in prefix:
            key = "cache" if "cache" in output else "past_key_values"
            if output.get(key) is None:
                raise ValueError("missing decode cache")
            output = model(torch.tensor([[token]], device="cuda"),
                           use_cache=True, **{key: output[key]})
        return output.logits[0, -1].float()


def record(scores, tokens):
    if not scores.isfinite().all():
        raise ValueError("nonfinite diagnostic logits")
    best = scores.topk(2).values
    return dict(winner=int(scores.argmax()), lead=float(best[0]-best[1]),
                scores={k: float(scores[v]) for k, v in tokens.items()})


def compare_panel(labels, answers, control):
    """Compare full-vocabulary winners without restricting predictions to letters."""
    gold = [labels["letters"][row["answer"]] for row in labels["rows"]]

    def correct(ids):
        return {i for i, (token, expected) in enumerate(zip(ids, gold, strict=True))
                if token == expected}

    hits = correct(control)
    engines = {}
    for name, ids in answers.items():
        actual = correct(ids)
        engines[name] = dict(correct=len(actual), missed_by_control=sorted(actual - hits),
                             missed_by_engine=sorted(hits - actual),
                             different=sum(a != b for a, b in zip(ids, control, strict=True)))
    return dict(ids=control, correct=len(hits), engines=engines)


def replay(report, source, panel, labels, perf, *, answers=None):
    import torch

    rows = verify_panel(panel.read_bytes(), labels)
    cases = diagnostic_cases(source, perf)
    model = eager_model(source, perf["identity"], report)
    report["control"].update(additional_cached_decode=True, precision=["bf16", "fp32_from_bf16"], tf32=False)
    del report["control"]["dtype"]
    old = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        for precision in report["control"]["precision"]:
            if precision == "fp32_from_bf16":
                model.float()
            disputed = {row["index"]: row for row in report["choices"]}
            indices = disputed if answers is None else range(len(rows))
            winners = []
            for i in indices:
                logits = eager_logits(model, rows[i]["tokens"])
                if i in disputed:
                    item = disputed[i]
                    item[precision] = record(logits, item["tokens"])
                if answers is not None:
                    winners.append(int(logits.argmax()))
            if answers is not None:
                report.setdefault("full_panel", {})[precision] = compare_panel(labels, answers, winners)
            for row in report["generations"]:
                prompt = cases[row["case"]][1] + row["prefix"]
                row[precision] = record(eager_logits(model, prompt), row["tokens"])
                if row.get("step"):
                    cached = cached_logits(model, prompt[:row["length"]], row["prefix"])
                    row[precision + "_cached"] = record(cached, row["tokens"])
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", nargs=5, type=Path, metavar="FILE",
                        help="labels, answers and ABBA per peer (vLLM and SGLang)")
    parser.add_argument("--replay", nargs=2, type=Path, metavar=("CHECKPOINT", "PANEL"))
    parser.add_argument("--full-panel", action="store_true",
                        help="also replay questions on which all three engines agree")
    args = parser.parse_args()
    if args.full_panel and not args.replay:
        parser.error("--full-panel requires --replay")
    raw = [read_report(p) for p in args.evidence]
    data = [json.loads(x) for x in raw]
    report = diagnose(*data)
    report["inputs_sha256"] = [hashlib.sha256(x).hexdigest() for x in raw]
    if args.replay:
        answers = None
        if args.full_panel:
            answers = {"muxrt": data[1]["answers"]["onnx"]}
            for quality in (data[1], data[3]):
                key = reference_engine(quality)
                answers[key] = quality["answers"][key]
        replay(report, *args.replay, data[0], data[2], answers=answers)
    print(json.dumps(report, indent=2, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
