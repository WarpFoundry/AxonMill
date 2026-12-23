"""Attribute output changes from two independent offline graph decisions."""
import argparse
import hashlib
import json
from pathlib import Path

from .retention import score, token


def compare(raw, control, peer, left, right, both):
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

    base, ref, a, b, ab = map(capture, (control, peer, left, right, both))

    def metrics(run):
        return dict(correct=sum(run[k] == labels[k] for k in labels),
                    changed=sum(run[k] != base[k] for k in labels),
                    disagreements=sum(run[k] != ref[k] for k in labels),
                    lost_control=sum(base[k] == labels[k] != run[k] for k in labels),
                    lost_peer=sum(ref[k] == labels[k] != run[k] for k in labels))

    # A restored token does not erase an unrelated loss on another prompt.
    return dict(quality_sha=digest, questions=len(labels), control=metrics(base),
                left=metrics(a), right=metrics(b), both=metrics(ab),
                joint_only=sum(a[k] == b[k] == base[k] != ab[k] for k in labels),
                cancelled=sum(ab[k] == base[k] and (a[k] != base[k] or b[k] != base[k])
                              for k in labels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    for name in ("control", "peer", "left", "right", "both"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    inputs = (args.control, args.peer, args.left, args.right, args.both)
    print(json.dumps(compare(args.panel.read_bytes(), *(json.loads(p.read_bytes()) for p in inputs)),
                     indent=2))
