"""Archive paired fixed-budget DFlash runs from the public MuxRT and SGLang endpoints."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

from evidence.lookup.report import compare_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("arms", nargs="+", metavar="NAME=TRIALS")
    parser.add_argument("--evaluator", required=True, type=Path)
    parser.add_argument("--stop-id", type=int, action="append", required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.evaluator.resolve()))
    from speculative import load_trials, summarize_role

    rows, hashes, stats = {}, {}, {}
    args.output.mkdir(parents=True, exist_ok=True)
    for arm in args.arms:
        name, source = arm.split("=", 1)
        path = Path(source)
        rows[name], _ = load_trials(path)
        raw = path.read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        (args.output / f"{name}.jsonl.gz").write_bytes(gzip.compress(raw, mtime=0))
        stats[name] = summarize_role(list(rows[name].values()))
    pairs = {name: compare_pair(trials, rows["official"], args.stop_id)
             for name, trials in rows.items() if name != "official"}
    result = dict(arms=stats, pairs_over_official=pairs, trace_sha256=hashes, stop_ids=args.stop_id)
    (args.output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
