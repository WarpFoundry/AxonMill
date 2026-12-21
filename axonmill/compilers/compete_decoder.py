"""Publish a measured incremental plan or a scheduler-bound batch width."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import subprocess

from . import strategies
from .select_regions import DEFAULT_SPEEDUP, score_argument
from .competition import measurement, measurement_argument, publish
from .strategies import bind_scheduler
from .prefix import build_deployment, graph_digest


def qualify(host, bases, candidates, screen, work, *, control, builder, scheduler):
    groups = []
    for i, base in enumerate(bases):
        group = {}
        for j, (name, rows, width) in enumerate([control, *candidates]):
            folder = work/str(i)/str(j)
            builder(host, base, folder, batch_size=width, greedy=True, prefill_rows=rows)
            if scheduler:
                bind_scheduler(folder, scheduler)
            group[name] = folder
        groups.append(group)
    return groups, {}


def confirm(host, staged, rows, expected, *, scheduler, generated=17):
    # Compare timed grouped or split requests with uninterrupted single requests.
    requests, sizes = [], []
    for row in rows:
        prompts = row["prompts"] if scheduler else [row["token_ids"]]
        sizes.append(len(prompts))
        for prompt in prompts:
            requests.append(dict(id=str(len(requests)), model="graph", task="forward",
                                 input=dict(token_ids=prompt, max_new_tokens=row["generated"] if scheduler else generated)))
    packet = "".join(json.dumps(req)+"\n" for req in requests)
    data = subprocess.check_output([host, "stream", staged/"deploy.json", "--reuse"], text=True,
                                   input=packet, timeout=180,
                                   env=dict(os.environ, MUXRT_POLICY=scheduler) if scheduler else None)
    tokens = []
    for req, line in zip(requests, data.splitlines(), strict=True):
        ids = json.loads(line)["ok"]["token_ids"]
        if (not isinstance(ids, list) or len(ids) != req["input"]["max_new_tokens"]
                or any(type(token) is not int or token < 0 for token in ids)):
            raise ValueError("invalid uninterrupted generation")
        tokens.append(ids)
    offset = 0
    for size, digest in zip(sizes, expected, strict=True):
        output = {str(i): tokens[offset+i] for i in range(size)} if scheduler else tokens[offset]
        if graph_digest(output) != digest:
            raise ValueError("uninterrupted generation differs from measured control")
        offset += size


def compete(host, bases, output, panels, measure, budget, repeats, choices, *,
            scheduler=None, prefill_rows=32, selector=strategies.speed, builder=build_deployment,
            min_speedup=DEFAULT_SPEEDUP, require_top_scores=False):
    if scheduler is not None and (scheduler not in ("interactive", "interactive-resident",
                                                      "interactive-measured", "round-robin")
                                  or type(prefill_rows) is not int or not 1 <= prefill_rows <= 512):
        raise ValueError("invalid scheduler or prefill block")
    if (len(choices) < 2 or len(set(choices)) != len(choices)
            or any(type(n) is not int or not 1 <= n <= (8 if scheduler else 512) for n in choices)
            or (scheduler and choices[0] != 1)):
        raise ValueError("expected distinct plans starting with the control")
    plans = [(("width" if scheduler else "rows")+str(n), prefill_rows if scheduler else n,
              n if scheduler else 1) for n in choices]
    plans[0] = ("original", *plans[0][1:])

    return publish(host, bases, plans[1:], output, panels,
                   partial(measure, decoder=not scheduler, scheduler=scheduler), budget, repeats, selector,
                   min_speedup=min_speedup, require_top_scores=require_top_scores,
                   qualify=partial(qualify, control=plans[0], builder=builder, scheduler=scheduler),
                   confirm=partial(confirm, scheduler=scheduler),
                   schema="burst-replay-v1" if scheduler else "decoder-replay-v1", scheduler=scheduler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("muxrt", "screen", "holdout", "output"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--base", type=Path, action="append", required=True)
    measurement_argument(parser)
    score_argument(parser)
    parser.add_argument("--builder", metavar="MODULE:FUNCTION")
    parser.add_argument("--selector", metavar="MODULE:FUNCTION")
    parser.add_argument("--max-session-mib", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=15)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--blocks", nargs="+", type=int)
    mode.add_argument("--widths", nargs="+", type=int)
    parser.add_argument("--scheduler")
    parser.add_argument("--prefill-rows", type=int)
    args = parser.parse_args()
    if bool(args.widths) != bool(args.scheduler) or (args.blocks and args.prefill_rows is not None):
        parser.error("--widths requires --scheduler, --blocks takes neither --scheduler nor --prefill-rows")
    panels = {k: json.loads(getattr(args, k).read_bytes()) for k in ("screen", "holdout")}
    print(json.dumps(compete(args.muxrt, args.base, args.output, panels, measurement(args.measure),
                             args.max_session_mib, args.repeats, args.blocks or args.widths,
                             min_speedup=args.min_speedup, require_top_scores=args.require_top_scores,
                             scheduler=args.scheduler, prefill_rows=32 if args.prefill_rows is None else args.prefill_rows,
                             builder=strategies.load(args.builder) if args.builder else build_deployment,
                             selector=strategies.load(args.selector) if args.selector else strategies.speed)))
