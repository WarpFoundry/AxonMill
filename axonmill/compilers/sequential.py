"""Screen offline plans for regressions against a native control and a peer."""
import argparse
import hashlib
import json
from pathlib import Path

from .retention import score, token


def _capture(report, questions, timing, gold, *, changed_choices=None):
    if (report["quality_sha"] != questions or report["timing_sha"] != timing
            or any(list(map(token, report[key])) != [0, 0, 0] for key in ("before", "after"))):
        raise ValueError("different panel or sampling clamps")
    answers = {}
    for row, (key, expected) in zip(report["rows"], gold.items(), strict=True):
        if token(row["id"]) != key or token(row["answer"]) != expected:
            raise ValueError("different question order or labels")
        choice = token(row["token"])
        reverse = token(row["reverse"])
        if choice != reverse:
            if changed_choices is None:
                raise ValueError("unstable answer")
            changed_choices[key] = reverse
        answers[key] = choice, score(row["score"]), score(row["reverse_score"])
    return answers


def _trace(report, samples, generated):
    def run(items):
        if len(items) != samples:
            raise ValueError("incomplete timing trace")
        result = []
        for item in items:
            if len(item["ids"]) != generated:
                raise ValueError("unexpected generation length")
            result.extend((token(t), score(p)) for t, p in
                          zip(item["ids"], item["token_logprobs"], strict=True))
        return result

    first, repeat = run(report["first"]), run(report["repeat"])
    if [t for t, _ in first] != [t for t, _ in repeat]:
        raise ValueError("unstable timing trace")
    return first + repeat


def differences(questions, timing, control, peer, candidate, *, history=(), report_peer_drift=False):
    """Return negative evidence only. The caller owns checkpoint identity."""
    labels, panel = json.loads(questions), json.loads(timing)
    gold = {token(r["id"]): token(labels["letters"][r["answer"]]) for r in labels["rows"]}
    samples, generated = len(panel["samples"]), token(panel["options"]["max_tokens"])
    tokenizer = panel["local_source_sha256"]["tokenizer.json"]
    reports = {"control": control, "peer": peer, "candidate": candidate}
    reports.update((f"history-{i}", r) for i, r in enumerate(history))
    if (not gold or len(gold) != len(labels["rows"]) or not samples or not generated
            or not isinstance(tokenizer, str) or not tokenizer or labels["tokenizer"] != tokenizer
            or any(r["tokenizer"] != tokenizer for r in reports.values())):
        raise ValueError("invalid panel or different tokenizer")
    qsha = hashlib.sha256(questions).hexdigest()
    tsha = hashlib.sha256(timing).hexdigest()
    answers, traces, score_drift = {}, {}, {}
    positives = {}
    for name, report in reports.items():
        reference = name == "peer" or name.startswith("history-")
        changes = {}
        rows = answers[name] = _capture(report, qsha, tsha, gold,
                                        changed_choices=changes if reference and report_peer_drift else None)
        if reference:
            # Either order establishes a positive. Choice drift still rejects the run.
            positives[name] = {k for k in gold if gold[k] in (rows[k][0], changes.get(k))}
        traces[name] = _trace(report, samples, generated)
        unstable = [k for k, (_, a, b) in rows.items() if a != b]
        cases = [i for i, (a, b) in enumerate(zip(report["first"], report["repeat"], strict=True))
                 if a["token_logprobs"] != b["token_logprobs"]]
        if unstable or cases or changes:
            score_drift[name] = dict(questions=unstable, timing_cases=cases)
            if changes:
                score_drift[name]["choice_changes"] = list(changes)
    base, plan = answers["control"], answers["candidate"]
    original, current = traces["control"], traces["candidate"]
    lost = [k for k in gold if base[k][0] == gold[k] and plan[k][0] != gold[k]]
    peer_losses = [k for k in gold if k in positives["peer"] and plan[k][0] != gold[k]]
    # A rebuild cannot erase a correct choice made by an earlier peer.
    required = set().union(*positives.values())
    required_losses = [k for k in gold if plan[k][0] != gold[k] and k in required]
    inherited = [k for k in required_losses if base[k][0] != gold[k]]
    changed = [k for k in gold if plan[k] != base[k]]
    drift = sum(x != y for x, y in zip(original, current, strict=True))
    return dict(quality_sha=qsha, timing_sha=tsha, questions=len(gold),
                changed_answers_or_scores=changed, changed_trace_positions=drift,
                trace_positions=len(original), lost_control=lost, inherited_peer_losses=inherited,
                peer_losses=peer_losses, required_losses=required_losses,
                prior_captures=len(positives)-1, score_drift=score_drift)


def screen(questions, timing, control, peer, candidate, *, history=()):
    """Require exact preservation for plans that claim to be lossless."""
    result = differences(questions, timing, control, peer, candidate, history=history)
    failed = any(result[k] for k in ("required_losses", "changed_answers_or_scores",
                                     "changed_trace_positions", "score_drift"))
    return dict(result, status="rejected" if failed else "needs_full_replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions", type=Path)
    parser.add_argument("timing", type=Path)
    parser.add_argument("--case", action="append", nargs=4, required=True,
                        metavar=("NAME", "CONTROL", "PEER", "CANDIDATE"))
    parser.add_argument("--history", action="append", nargs=2, default=[],
                        metavar=("NAME", "EARLIER_PEER"))
    args = parser.parse_args()
    history = {name: [] for name, *_ in args.case}
    for name, path in args.history:
        if name not in history:
            parser.error(f"unknown checkpoint in history: {name}")
        history[name].append(Path(path))
    questions, timing = args.questions.read_bytes(), args.timing.read_bytes()
    reports = {}
    for name, *paths in args.case:
        if not name.strip() or name in reports:
            parser.error("expected distinct checkpoint names")
        try:
            captures = [json.loads(Path(p).read_bytes()) for p in paths]
            reports[name] = screen(questions, timing, *captures,
                                   history=[json.loads(p.read_bytes()) for p in history[name]])
        except (ValueError, KeyError, TypeError, OSError) as exc:
            parser.error(f"{name}: {exc}")
    print(json.dumps(reports, indent=2))
    return int(any(r["status"] == "rejected" for r in reports.values()))


if __name__ == "__main__":
    raise SystemExit(main())
