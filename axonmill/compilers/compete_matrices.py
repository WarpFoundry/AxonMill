"""Build and measure mixed-length BF16 matrix deployments from standard exports."""
import argparse
from functools import partial
import json
from pathlib import Path
import subprocess

from . import strategies
from .competition import publish
from .strategies import bind_scheduler
from .native_regions import replay
from .prefix import graph_digest


def build(host, source, folder, *, bounds, width):
    subprocess.run([host, "import", "--graph", source, folder, "--row-range", *map(str, bounds),
                    "--batch-size", str(width)], check=True, stdout=subprocess.DEVNULL, timeout=300)


def qualify(host, bases, candidates, screen, work, *, bounds, scheduler, builder):
    groups = []
    for i, source in enumerate(bases):
        group = {}
        for name, width in [("original", 1), *candidates]:
            folder = work/str(i)/name
            builder(host, source, folder, bounds=bounds, width=width)
            manifest = json.loads((folder/"package/muxrt_model.json").read_bytes())
            target = manifest["targets"]["cuda"]
            if target["max_sessions"] != width or target["worker_options"]["graph"]["row_range"] != list(bounds):
                raise ValueError("builder changed matrix width or bounds")
            bind_scheduler(folder, scheduler)
            group[name] = folder
        groups.append(group)
    return groups, {}


def confirm(host, staged, panel, expected):
    cases = [dict(values=x) for group in panel for x in group["matrices"]]
    outputs = iter(json.loads(replay(host, staged, cases)))
    for case, digest in zip(panel, expected, strict=True):
        actual = {str(i): next(outputs) for i in range(len(case["matrices"]))}
        if graph_digest(actual) != digest:
            raise ValueError("individual matrix responses differ from grouped control")


def compete(host, sources, output, panels, measure, budget, repeats, widths, bounds, scheduler,
            *, builder=build, selector=strategies.speed):
    if (len(widths) < 2 or widths[0] != 1 or len(set(widths)) != len(widths)
            or any(type(n) is not int or not 1 <= n <= 8 for n in widths)
            or len(bounds) != 2 or any(type(n) is not int for n in bounds)
            or not 1 <= bounds[0] < bounds[1] <= 262144):
        raise ValueError("expected a row range and distinct widths starting with one")
    candidates = [("width"+str(n), n) for n in widths[1:]]
    return publish(host, sources, candidates, output, panels, partial(measure, scheduler=scheduler, matrix=True),
                   budget, repeats, selector, schema="matrix-replay-v1", scheduler=scheduler,
                   qualify=partial(qualify, bounds=bounds, scheduler=scheduler, builder=builder), confirm=confirm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("muxrt", "screen", "holdout", "output"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--source", type=Path, action="append", required=True)
    parser.add_argument("--measure", required=True)
    parser.add_argument("--builder")
    parser.add_argument("--selector")
    parser.add_argument("--scheduler", required=True)
    parser.add_argument("--max-session-mib", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--row-range", type=int, nargs=2, required=True)
    parser.add_argument("--widths", type=int, nargs="+", required=True)
    args = parser.parse_args()
    panels = {k: json.loads(getattr(args, k).read_bytes()) for k in ("screen", "holdout")}
    print(json.dumps(compete(args.muxrt, args.source, args.output, panels, strategies.load(args.measure),
                             args.max_session_mib, args.repeats, args.widths, args.row_range, args.scheduler,
                             builder=strategies.load(args.builder) if args.builder else build,
                             selector=strategies.load(args.selector) if args.selector else strategies.speed)))
