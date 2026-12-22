"""Compare each service log probability with the source at that same token."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

from .retention import token


def score(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value > 0:
        raise ValueError("invalid log probability")
    return value


def summarize(raw, reference, run):
    digest = hashlib.sha256(raw).hexdigest()
    panel = json.loads(raw)
    if (not panel["rows"] or run["mode"] != "quality" or run["peer"] == "self" or
            any(r["panel_sha256"] != digest for r in (reference, run))):
        raise ValueError("missing or mismatched comparison")
    seen, groups = set(), {}
    for q, ref, sample in zip(panel["rows"], reference["samples"], run["samples"], strict=True):
        key = token(q["id"])
        if (key in seen or key != token(ref["id"]) or key != token(sample["id"])
                or token(sample["answer"]) != panel["letters"][q["answer"]]):
            raise ValueError("duplicate, reordered or relabelled question")
        seen.add(key)
        values = {token(i): score(x) for i, x in ref["scores"]}
        top = token(ref["token"])
        if (len(values) != len(ref["scores"]) or top not in values or
                values[top] != max(values.values())):
            raise ValueError("invalid source choices")
        length = len(q["tokens"])
        if not length:
            raise ValueError("empty prompt")
        bucket = 1 << (length-1).bit_length()
        for side in ("local", "peer"):
            selected = token(sample[side])
            if selected not in values:
                raise ValueError("unobserved source score")
            error = abs(score(sample[side+"_logprob"])-values[selected])
            for name in ("all", str(bucket)):
                groups.setdefault(name, {}).setdefault(side, []).append((top == selected, error))

    def metrics(rows):
        errors = [x for _, x in rows]
        same = [x for match, x in rows if match]
        return dict(count=len(rows), matches=len(same), median_abs=statistics.median(errors),
                    mean_abs=statistics.mean(errors), max_abs=max(errors),
                    same_id_median_abs=statistics.median(same) if same else None)
    return {k: {side: metrics(rows) for side, rows in v.items()} for k, v in groups.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("panel", "reference", "run"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.panel.read_bytes(), json.loads(args.reference.read_bytes()),
                               json.loads(args.run.read_bytes())), indent=2))
