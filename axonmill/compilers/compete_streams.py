"""Measure direct stream profiles on immutable single-session graph packages."""
import json
import os
from functools import partial
from pathlib import Path
import shutil
import subprocess

from . import competition, external, strategies
from .compete_decoder import confirm as confirm_decoder
from .prefix import graph_digest
from .select_regions import score_argument, stream_profile


def stage(host, bases, candidates, screen, work):
    groups = []
    for index, base in enumerate(bases):
        deploy = json.loads((base/"deploy.json").read_bytes())
        if graph_digest(deploy) != graph_digest(dict(models=[dict(device="gpu", path="package", prewarm=False)])):
            raise ValueError("expected an unprofiled local graph deployment")
        group = {}
        for i, (name, profile) in enumerate([("original", stream_profile(1, "inherit")), *candidates]):
            dest = work/str(index)/str(i)
            dest.mkdir(parents=True)
            # One private copy per import. The profiles share immutable files
            # until the winner moves out of the temporary competition tree.
            if i == 0:
                shutil.copytree(base/"package", dest/"package")
            else:
                shutil.copytree(group["original"]/"package", dest/"package", copy_function=os.link)
            for file in ("mapping.json", "prefix-plan.json", "native-check.json"):
                if (base/file).is_file():
                    shutil.copy2(base/file, dest/file)
            competition.save(dest/"deploy.json", dict(deploy, direct_stream=profile))
            group[name] = dest
        groups.append(group)
    return groups, {}


def confirm_matrix(host, staged, rows, expected):
    jobs = [dict(id=str(i), model="graph", task="forward", input=row) for i, row in enumerate(rows)]
    data = "".join(json.dumps(job, allow_nan=False)+"\n" for job in jobs)
    replies = subprocess.check_output([host, "stream", staged/"deploy.json", "--reuse"], text=True,
                                      input=data, timeout=180)
    if [graph_digest(json.loads(line)["ok"]) for line in replies.splitlines()] != expected:
        raise ValueError("published stream differs from measured control")


def run(args):
    if "MUXRT_CPU_PLACEMENT" in os.environ:
        raise ValueError("unset MUXRT_CPU_PLACEMENT before comparing profiles")
    panels = {k: json.loads(getattr(args, k).read_bytes()) for k in ("screen", "holdout")}
    candidates = [(name, stream_profile(int(turns), placement)) for name, turns, placement in args.profile]
    if len({graph_digest(profile) for _, profile in candidates} |
           {graph_digest(stream_profile(1, "inherit"))}) != len(candidates)+1:
        raise ValueError("duplicate stream profile")
    selector = external.selector(args.select_with) if args.select_with else strategies.speed
    result = competition.publish(
        args.muxrt, args.base, candidates, args.output, panels,
        partial(competition.measure_installed, decoder=args.decoder), args.max_session_mib,
        args.repeats, selector, qualify=stage, min_speedup=args.min_speedup,
        confirm=partial(confirm_decoder, scheduler=None) if args.decoder else confirm_matrix,
        require_top_scores=args.require_top_scores,
        schema="decoder-replay-v1" if args.decoder else "static-replay-v1")
    print(json.dumps(result, indent=2))


def register(commands):
    cmd = commands.add_parser("compete-streams-v1", description=__doc__, allow_abbrev=False)
    cmd.set_defaults(run=run)
    for name in ("muxrt", "output", "screen", "holdout"):
        cmd.add_argument("--"+name, type=Path, required=True)
    cmd.add_argument("--base", type=Path, action="append", required=True)
    cmd.add_argument("--profile", nargs=3, action="append", required=True, metavar=("NAME", "TURNS", "PLACEMENT"))
    score_argument(cmd)
    cmd.add_argument("--decoder", action="store_true")
    cmd.add_argument("--max-session-mib", type=int, required=True)
    cmd.add_argument("--min-speedup", type=float, default=1.0)
    cmd.add_argument("--repeats", type=int, default=15)
    cmd.add_argument("--select-with", type=Path)
