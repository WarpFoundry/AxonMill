"""Archive prompt-lookup traces and compare identical inputs, rounds and token budgets."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys


def through_stop(tokens, stops):
    for i, token in enumerate(tokens):
        if token in stops:
            return tokens[:i + 1]
    return tokens


def compare_pair(left, right, stops):
    ids = sorted({key[1] for key in left})
    if left.keys() != right.keys():
        raise ValueError("arms must cover identical prompt IDs and repeats")
    times = {i: [0., 0.] for i in ids}
    matches = Counter()
    errors = {}
    stop_errors = set()
    stop_matches = 0
    for key in sorted(left):
        a, b = left[key], right[key]
        if a["input_sha256"] != b["input_sha256"]:
            raise ValueError(f"prompt tokens differ at {key}")
        times[key[1]][0] += a["elapsed_s"]
        times[key[1]][1] += b["elapsed_s"]
        x, = a["token_ids"]
        y, = b["token_ids"]
        if len(x) != len(y):
            raise ValueError(f"output budgets differ at {key}")
        if through_stop(x, stops) == through_stop(y, stops):
            stop_matches += 1
        else:
            stop_errors.add(key[1])
        if x == y:
            matches[key[1]] += 1
        else:
            errors.setdefault(key[1], next(i for i, pair in enumerate(zip(x, y)) if pair[0] != pair[1]))
    rng = random.Random(20261203)
    ratios = []
    for _ in range(4096):
        sample = rng.choices(ids, k=len(ids))
        # Matched token budgets cancel in the ratio of pooled throughput.
        ratios.append(sum(times[i][1] for i in sample) / sum(times[i][0] for i in sample))
    ratios.sort()
    return dict(exact_requests=sum(matches.values()), requests=len(left),
                exact_prompt_ids_all_repeats=len(ids)-len(errors), unique_prompts=len(ids),
                exact_through_first_stop_requests=stop_matches,
                exact_through_first_stop_unique=len(ids) - len(stop_errors),
                first_differing_token_zero_based=errors,
                throughput_ratio=sum(t[1] for t in times.values())/sum(t[0] for t in times.values()),
                paired_prompt_bootstrap_95=[ratios[102], ratios[-103]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("runs", "output", "evaluator"):
        parser.add_argument(field, type=Path)
    parser.add_argument("model")
    parser.add_argument("--stop-id", type=int, action="append", required=True)
    parser.add_argument("--prefix", default="", help="run directory prefix for a separate workload")
    parser.add_argument("--arms", nargs="+", default=["ar", "official", "muxrt-ar", "muxrt", "graph"])
    args = parser.parse_args()
    sys.path.insert(0, str(args.evaluator.resolve()))
    from speculative import load_trials, summarize_role

    args.output.mkdir(parents=True, exist_ok=True)
    trials, summary, hashes = {}, {}, {}
    for arm in args.arms:
        path = args.runs / f"{args.prefix}{args.model}-{arm}" / "trials.jsonl"
        raw = path.read_bytes()
        rows, _ = load_trials(path)
        trials[arm] = rows
        (args.output / f"{arm}.jsonl.gz").write_bytes(gzip.compress(raw, mtime=0))
        hashes[arm] = hashlib.sha256(raw).hexdigest()
        summary[arm] = summarize_role(list(rows.values()))
        totals = sum(row["returned_tokens"] for row in rows.values())
        summary[arm]["raw_returned_tokens"] = totals
        summary[arm]["raw_returned_tok_s"] = totals / summary[arm]["elapsed_s"]
    pairs = {}
    for arm in args.arms:
        if arm in ("ar", "official"):
            continue
        for ref in ("ar", "official"):
            if ref in trials:
                pairs[f"{arm}_over_{ref}"] = compare_pair(trials[arm], trials[ref], args.stop_id)
    if "ar" in trials and "official" in trials:
        pairs["official_over_ar"] = compare_pair(trials["official"], trials["ar"], args.stop_id)
    report = dict(model=args.model, stop_ids=args.stop_id, arms=summary, pairs=pairs, trace_sha256=hashes)
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
