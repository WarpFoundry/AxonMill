"""Build and measure mixed-length BF16 matrix deployments from standard exports."""
import argparse
from functools import partial
import json
from pathlib import Path
import subprocess

from .prefix import graph_command
from . import strategies
from .select_regions import DEFAULT_SPEEDUP
from .competition import measurement, measurement_argument, publish
from .strategies import bind_scheduler
from .native_regions import replay
from .prefix import graph_digest


def build(host, source, folder, *, bounds, width, max_iterations=None):
    extra = ["--max-iterations", str(max_iterations)] if max_iterations is not None else []
    subprocess.run([*graph_command(host), source, folder, "--row-range", *map(str, bounds),
                    "--batch-size", str(width), *extra], check=True, stdout=subprocess.DEVNULL, timeout=300)


def qualify(host, bases, candidates, screen, work, *, bounds, scheduler, builder, max_iterations):
    options = dict(max_iterations=max_iterations) if max_iterations is not None else {}
    groups = []
    for i, source in enumerate(bases):
        group = {}
        for name, width in [("original", 1), *candidates]:
            folder = work/str(i)/name
            builder(host, source, folder, bounds=bounds, width=width, **options)
            manifest = json.loads((folder/"package/muxrt_model.json").read_bytes())
            target = manifest["targets"]["cuda"]
            graph = target["worker_options"]["graph"]
            if (target["max_sessions"] != width or graph["row_range"] != list(bounds)
                    or graph.get("max_iterations") != max_iterations):
                raise ValueError("builder changed matrix width or bounds")
            bind_scheduler(folder, scheduler)
            group[name] = folder
        groups.append(group)
    return groups, {}


def confirm(host, staged, panel, expected):
    cases = []
    for group in panel:
        for i, values in enumerate(group["matrices"]):
            request = dict(values=values)
            if "iterations" in group:
                request["iterations"] = group["iterations"][i]
            cases.append(request)
    outputs = iter(json.loads(replay(host, staged, cases)))
    for case, digest in zip(panel, expected, strict=True):
        actual = {str(i): next(outputs) for i in range(len(case["matrices"]))}
        if graph_digest(actual) != digest:
            raise ValueError("individual matrix responses differ from grouped control")


def compete(host, sources, output, panels, measure, budget, repeats, widths, bounds, scheduler,
            *, max_iterations=None, builder=build, selector=strategies.speed, min_speedup=DEFAULT_SPEEDUP):
    if max_iterations is not None and (type(max_iterations) is not int or not 2 <= max_iterations < 2**32):
        raise ValueError("invalid iteration bound")
    if (len(widths) < 2 or widths[0] != 1 or len(set(widths)) != len(widths)
            or any(type(n) is not int or not 1 <= n <= 8 for n in widths)
            or len(bounds) != 2 or any(type(n) is not int for n in bounds)
            or not 1 <= bounds[0] < bounds[1] <= 262144):
        raise ValueError("expected a row range and distinct widths starting with one")
    candidates = [("width"+str(n), n) for n in widths[1:]]
    return publish(host, sources, candidates, output, panels, partial(measure, scheduler=scheduler, matrix=True),
                   budget, repeats, selector, schema="matrix-replay-v1", scheduler=scheduler,
                   min_speedup=min_speedup,
                   qualify=partial(qualify, bounds=bounds, scheduler=scheduler, builder=builder,
                                   max_iterations=max_iterations), confirm=confirm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("muxrt", "screen", "holdout", "output"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--source", type=Path, action="append", required=True)
    measurement_argument(parser)
    parser.add_argument("--builder")
    parser.add_argument("--selector")
    parser.add_argument("--scheduler", required=True)
    parser.add_argument("--max-session-mib", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--row-range", type=int, nargs=2, required=True)
    parser.add_argument("--max-iterations", type=int)
    parser.add_argument("--widths", type=int, nargs="+", required=True)
    args = parser.parse_args()
    panels = {k: json.loads(getattr(args, k).read_bytes()) for k in ("screen", "holdout")}
    print(json.dumps(compete(args.muxrt, args.source, args.output, panels, measurement(args.measure),
                             args.max_session_mib, args.repeats, args.widths, args.row_range, args.scheduler,
                             min_speedup=args.min_speedup,
                             max_iterations=args.max_iterations,
                             builder=strategies.load(args.builder) if args.builder else build,
                             selector=strategies.load(args.selector) if args.selector else strategies.speed)))
