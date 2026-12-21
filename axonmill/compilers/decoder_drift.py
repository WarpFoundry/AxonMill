"""Compare three greedy outputs only while all engines share a token history."""
import argparse
import hashlib
import json
from pathlib import Path

from .choice_quality import reference_engine
from .qualify_decoder import qualify_both
from .score_differences import diagnostic_cases, eager_logits, eager_model, margin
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


def split_drift(labels, quality, trace, answers_digest):
    """Separate prompt segmentation changes from disagreements with peers."""
    expected = quality["identities"]["onnx"]
    if (trace["answers_sha256"] != answers_digest or trace["panel_sha256"] != labels["prefix"]
            or trace["identity"] != dict(expected, worker_sha256=trace["identity"]["worker_sha256"])):
        raise ValueError("different split replay inputs")
    changed, winners, ties, missed = [], [], [], []
    for i, (row, token, sample) in enumerate(zip(labels["rows"], quality["answers"]["onnx"],
                                                  trace["rows"], strict=True)):
        whole, split = sample["whole"], sample["split"]
        if len(whole) != 8 or len(split) != 8 or not 2 <= sample["length"] < quality["capacity"]:
            raise ValueError("incomplete split replay")
        gold = labels["letters"][row["answer"]]
        initial = margin(whole, token, gold)
        resumed = margin(split, split[0][0], gold)
        if not initial["lead"]:
            ties.append(i)
        if whole != split:
            changed.append(i)
        if resumed["winner"] != token:
            winners.append(i)
        if token != gold:
            missed.append(dict(index=i, whole=initial, split=resumed))
    return dict(rows=len(trace["rows"]), top8_changes=changed, winner_changes=winners,
                ties=ties, misses=missed, worker_sha256=trace["identity"]["worker_sha256"],
                host_sha256=trace["host_sha256"])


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


def compare_capture(report, checkpoint, panel, exports, labels, quality, answers, receipt, forward_trace=None):
    import torch
    from .artifacts import sha
    from .capture_drift import check_replacement, forward_winners, probe, verify_sources

    rows = verify_panel(panel.read_bytes(), labels)
    sources = quality["sources"]
    if receipt:
        sources = check_replacement(quality, json.loads(receipt.read_bytes()))
        report["replacement_receipt_sha256"] = sha(receipt)
    pt2, external = verify_sources(exports, sources)
    if forward_trace:
        raw = read_report(forward_trace)
        trace = json.loads(raw)
        native = forward_winners(trace, quality, sources, [r["tokens"] for r in rows])
        answers = dict(answers, native_forward=native)
        report["native_forward"] = dict(trace_sha256=hashlib.sha256(raw).hexdigest(),
                                        worker=trace["worker"], manifest=trace["manifest"],
                                        **compare_panel(labels, answers, native))
    model = eager_model(checkpoint, quality["identities"]["pt2"], report)
    program = torch.export.load(pt2).module().cuda()
    capacity = quality["capacity"]
    winners = {"eager": [], "padded": [], "pt2": []}
    changes = []
    for i, row in enumerate(rows):
        tokens = row["tokens"]
        padded, captured, count, error = probe(model, program, tokens, capacity)
        winners["eager"].append(int(eager_logits(model, tokens).argmax()))
        winners["padded"].append(padded)
        winners["pt2"].append(captured)
        if count:
            changes.append(dict(index=i, changed_logits=count, max_error=error))
    stages = {name: compare_panel(labels, answers, ids) for name, ids in winners.items()}
    report["capture"] = dict(capacity=capacity, sources=sources, external=external,
                             stages=stages, score_differences=changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", nargs=5, type=Path, metavar="FILE",
                        help="labels, answers and ABBA per peer (vLLM and SGLang)")
    parser.add_argument("--replay", nargs=2, type=Path, metavar=("CHECKPOINT", "PANEL"))
    parser.add_argument("--split-trace", type=Path,
                        help="native last-token split scores bound to the first answers file")
    parser.add_argument("--full-panel", action="store_true",
                        help="also replay questions on which all three engines agree")
    parser.add_argument("--exports", type=Path,
                        help="compare the reloaded PT2 capture and checkpoint on identical padded prompts")
    parser.add_argument("--forward-trace", type=Path,
                        help="compare both native full imports with padded capture and incremental answers")
    parser.add_argument("--pair-receipt", type=Path,
                        help="check a replacement PT2 with unchanged ONNX, native manifest and weights")
    args = parser.parse_args()
    if args.forward_trace and not args.exports:
        parser.error("--forward-trace requires --exports")
    if args.pair_receipt and not args.exports:
        parser.error("--pair-receipt requires --exports")
    if args.exports and not args.full_panel:
        parser.error("--exports requires --full-panel and --replay")
    if args.full_panel and not args.replay:
        parser.error("--full-panel requires --replay")
    raw = [read_report(p) for p in args.evidence]
    data = [json.loads(x) for x in raw]
    report = diagnose(*data)
    report["inputs_sha256"] = [hashlib.sha256(x).hexdigest() for x in raw]
    if args.split_trace:
        trace = read_report(args.split_trace)
        split = split_drift(data[0], data[1], json.loads(trace),
                            hashlib.sha256(args.evidence[1].read_bytes()).hexdigest())
        losses = {row["index"] for row in report["choices"] if row["lost"]}
        split["peer_losses"] = [r for r in split.pop("misses") if r["index"] in losses]
        report["split_replay"] = dict(split, trace_sha256=hashlib.sha256(trace).hexdigest())
    if args.replay:
        answers = None
        if args.full_panel:
            answers = {"muxrt": data[1]["answers"]["onnx"]}
            for quality in (data[1], data[3]):
                key = reference_engine(quality)
                answers[key] = quality["answers"][key]
        if args.exports:
            compare_capture(report, *args.replay, args.exports, data[0], data[1], answers, args.pair_receipt, args.forward_trace)
        else:
            replay(report, *args.replay, data[0], data[2], answers=answers)
    print(json.dumps(report, indent=2, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
