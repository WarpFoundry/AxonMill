"""Attribute output changes from two independent offline graph decisions."""
import argparse
import hashlib
import json
from pathlib import Path

from .retention import score, token


def _panel(raw, control, peer, *plans):
    """Compare complete captures in panel order. Never select on individual rows."""
    panel = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    labels = {token(q["id"]): token(panel["letters"][q["answer"]]) for q in panel["rows"]}
    if not labels or len(labels) != len(panel["rows"]) or not panel["tokenizer"]:
        raise ValueError("empty or duplicate panel")

    def capture(report):
        if report["quality_sha"] != digest or report["tokenizer"] != panel["tokenizer"]:
            raise ValueError("different panel or tokenizer")
        result = {}
        for row, (key, answer) in zip(report["rows"], labels.items(), strict=True):
            if token(row["id"]) != key or token(row.get("answer", answer)) != answer:
                raise ValueError("question order or answer mismatch")
            choice = token(row["token"])
            if token(row.get("reverse", choice)) != choice:
                raise ValueError("unstable capture")
            score(row["score"])
            result[key] = choice
        return result

    base, ref, *runs = map(capture, (control, peer, *plans))

    def metrics(run):
        return dict(correct=sum(run[k] == labels[k] for k in labels),
                    changed=sum(run[k] != base[k] for k in labels),
                    disagreements=sum(run[k] != ref[k] for k in labels),
                    lost_control=sum(base[k] == labels[k] != run[k] for k in labels),
                    lost_peer=sum(ref[k] == labels[k] != run[k] for k in labels))

    return digest, base, runs, metrics


def screen(raw, control, peer, candidate):
    """Describe one change without inferring eligibility from average score drift."""
    digest, base, (plan,), metrics = _panel(raw, control, peer, candidate)

    def distances(run):
        # These are scores of each run's own choice. Only a common token
        # permits an actual log-probability comparison. Hold the set fixed.
        return [abs(x["score"] - y["score"]) for x, y, b, c in zip(
            run["rows"], peer["rows"], control["rows"], candidate["rows"], strict=True)
                if b["token"] == c["token"] == y["token"]]

    def mean(values):
        return sum(values) / len(values) if values else None

    before, after = distances(control), distances(candidate)
    return dict(quality_sha=digest, questions=len(base), control=metrics(base),
                candidate=metrics(plan), same_choice=len(before),
                control_mean_abs_error=mean(before), candidate_mean_abs_error=mean(after))


def compare(raw, control, peer, left, right, both):
    """Measure interactions between two decisions and their combined build."""
    digest, base, (a, b, ab), metrics = _panel(raw, control, peer, left, right, both)
    # A restored token does not erase an unrelated loss on another prompt.
    return dict(quality_sha=digest, questions=len(base), control=metrics(base),
                left=metrics(a), right=metrics(b), both=metrics(ab),
                joint_only=sum(a[k] == b[k] == base[k] != ab[k] for k in base),
                cancelled=sum(ab[k] == base[k] and (a[k] != base[k] or b[k] != base[k])
                              for k in base))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("peer", type=Path)
    parser.add_argument("plans", type=Path, nargs="+", help="one candidate or LEFT RIGHT BOTH")
    args = parser.parse_args()
    if len(args.plans) not in (1, 3):
        parser.error("supply one candidate or the three interaction captures")
    inputs = (args.control, args.peer, *args.plans)
    evaluate = screen if len(args.plans) == 1 else compare
    print(json.dumps(evaluate(args.panel.read_bytes(), *(json.loads(p.read_bytes()) for p in inputs)),
                     indent=2))
