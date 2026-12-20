"""Select a non-regressing descriptor from matched native worker replays."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median


def digest(value):
    if not isinstance(value, str) or len(value) != 64 or len(bytes.fromhex(value)) != 32:
        raise ValueError("bad artifact hash")
    return value


def rank(report):
    cases = report["rgb_sha256"]
    n = len(cases)
    variants = report["variants"]
    if (n < 3 or len(variants) < 2 or len(report["orders"]) != n
            or any(sorted(order) != list(range(len(variants))) for order in report["orders"])):
        raise ValueError("incomplete paired measurements")
    for output in cases:
        digest(output)
    scores = {}
    for item in variants:
        samples = item["request_ms"]
        key = digest(item["descriptor_sha256"])
        memory = item["session_mib"]
        if (key in scores or len(samples) != n or type(memory) is not int or memory < 0
                or any(type(x) not in (int, float) or x <= 0 or not math.isfinite(x) for x in samples)):
            raise ValueError("invalid variant")
        scores[key] = (median(samples), memory)
    base = next(iter(scores))
    times = variants[0]["request_ms"]
    winner = base
    for item in variants[1:]:
        key = item["descriptor_sha256"]
        wins = sum(a < b for a, b in zip(item["request_ms"], times, strict=True))
        if (scores[key][1] <= scores[base][1] and scores[key][0] < scores[winner][0]
                and wins > n/2):
            winner = key
    return base, winner


def qualify(screen, holdout, candidate):
    for field in ("hardware", "files", "sdk_sha256", "worker_sha256"):
        if not screen[field] or screen[field] != holdout[field]:
            raise ValueError(f"changed {field}")
    def seeds(report):
        return set(range(report["seed"]-2, report["seed"]+len(report["rgb_sha256"])))
    if seeds(screen) & seeds(holdout):
        raise ValueError("overlapping validation seeds")
    base, best = rank(screen)
    if (best == base or rank(holdout) != (base, best)
            or hashlib.sha256(candidate).hexdigest() != best):
        raise ValueError("no confirmed candidate")
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path)
    parser.add_argument("--holdout", type=Path)
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    data = json.loads(args.screen.read_bytes())
    if args.holdout and args.candidate:
        print(qualify(data, json.loads(args.holdout.read_bytes()), args.candidate.read_bytes()))
    elif args.holdout or args.candidate:
        parser.error("provide holdout and candidate together")
    else:
        print(rank(data)[1])
