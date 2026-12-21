"""Build independent native alternatives, measure survivors and publish one deployment."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

from . import strategies
from .native_regions import build, replay
from .prefix import graph_digest
from .select_regions import DEFAULT_SPEEDUP
from .competition import measurement, measurement_argument, publish


def qualify(host, bases, candidates, screen, work):
    groups = [dict(original=base) for base in bases]
    seen, rejected = {}, {}
    for index, (name, library, provider) in enumerate(candidates):
        trial = work/str(index)
        try:
            receipts = [build(host, base, trial/str(i), library, None, screen, providers=[provider])
                        for i, base in enumerate(bases)]
        except (ValueError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            if isinstance(error, ValueError):
                rejected[name] = str(error)
            else:
                rejected[name] = type(error).__name__
            if trial.exists():
                shutil.rmtree(trial)
            continue
        if any(row != receipts[0] for row in receipts[1:]):
            raise ValueError("candidate differs across captures")
        key = graph_digest(receipts[0]["files"])
        if key in seen:
            rejected[name] = "duplicate of "+seen[key]
            shutil.rmtree(trial)
            continue
        seen[key] = name
        for i, group in enumerate(groups):
            group[name] = trial/str(i)
    return groups, rejected


def compete(host, bases, candidates, output, panels, measure, budget, repeats, selector=strategies.speed, *, min_speedup=DEFAULT_SPEEDUP):
    def confirm(host, staged, rows, expected):
        if replay(host, staged, rows) != replay(host, bases[0], rows):
            raise ValueError("published deployment differs from control")

    return publish(host, bases, candidates, output, panels, measure, budget, repeats, selector,
                   min_speedup=min_speedup,
                   qualify=qualify, confirm=confirm, schema="static-replay-v1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("muxrt", "screen", "holdout", "output"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--base", type=Path, action="append", required=True)
    parser.add_argument("--candidate", nargs=3, action="append", required=True,
                        metavar=("NAME", "LIBRARY", "MODULE:PROVIDER"))
    measurement_argument(parser)
    parser.add_argument("--selector", metavar="MODULE:FUNCTION")
    parser.add_argument("--max-session-mib", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    candidates = [(name, Path(lib), strategies.load(spec)) for name, lib, spec in args.candidate]
    panels = {k: json.loads(getattr(args, k).read_bytes()) for k in ("screen", "holdout")}
    print(json.dumps(compete(args.muxrt, args.base, candidates, args.output, panels,
                             measurement(args.measure), args.max_session_mib, args.repeats,
                             min_speedup=args.min_speedup,
                             selector=strategies.load(args.selector) if args.selector else strategies.speed)))
