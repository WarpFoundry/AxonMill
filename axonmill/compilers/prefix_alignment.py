"""Compare greedy candidates on the intersection of identical generated prefixes."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from .retention import token
from .score_alignment import score


def trace(row, side):
    ids, scores = row[side]["ids"], row[side]["token_logprobs"]
    if not ids or not isinstance(ids, list) or not isinstance(scores, list):
        raise ValueError("expected a nonempty trace")
    return [(token(i), score(p)) for i, p in zip(ids, scores, strict=True)]


def compare(raw, reference, candidates):
    digest = hashlib.sha256(raw).hexdigest()
    prompts = json.loads(raw)["samples"]
    if (not prompts or reference["mode"] != "timing" or reference["peer"] == "self"
            or reference["greedy_verified"] is not True or not candidates or "local" in candidates):
        raise ValueError("expected paired greedy reference and named candidates")
    runs = {"local": reference, **candidates}
    for name, report in runs.items():
        if (report["panel_sha256"] != digest or len(report["samples"]) != len(prompts)
                or (name != "local" and report["mode"] != "trace")):
            raise ValueError("incompatible panel or mode")
    counts = {name: [] for name in runs}
    errors = {name: [] for name in runs}
    for i, prompt in enumerate(prompts):
        target = trace(reference["samples"][i], "peer")
        samples = {}
        for name, report in runs.items():
            row = report["samples"][i]
            if token(row["case"]) != i or token(row["length"]) != len(prompt["prompt"]):
                raise ValueError("trace order or length mismatch")
            values = samples[name] = trace(row, "local")
            if len(values) != len(target):
                raise ValueError("unequal generation lengths")
            stop = next((j for j, (a, b) in enumerate(zip(target, values))
                         if a[0] != b[0]), len(target))
            counts[name].append(stop)
        common = min(v[-1] for v in counts.values())
        for name, values in samples.items():
            errors[name].extend(abs(values[j][1] - target[j][1]) for j in range(common))
    return {"panel_sha256": digest, "prompts": len(prompts),
            "runs": {k: {"first_matches": sum(n > 0 for n in counts[k]),
                         "prefix_tokens": sum(counts[k]), "shared_scores": len(v),
                         "shared_mae": mean(v) if v else None} for k, v in errors.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidates", type=Path, nargs="+")
    args = parser.parse_args()
    runs = {p.stem: json.loads(p.read_bytes()) for p in args.candidates}
    if len(runs) != len(args.candidates):
        parser.error("duplicate candidate name")
    print(json.dumps(compare(args.panel.read_bytes(), json.loads(args.reference.read_bytes()), runs)))


if __name__ == "__main__":
    main()
