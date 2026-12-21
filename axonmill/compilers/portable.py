"""Offline deployment and independent replay checks for a standalone optimizer."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from . import check_mixed_graphs, denoiser_plan, feedback, prefix, strategies


def deploy(args):
    options = {}
    if args.feedback:
        search = feedback.decoder if args.task == "decoder" else feedback.denoiser
        options.update(providers=[strategies.incumbent], searches=[search])
    if args.task == "decoder":
        prefix.build_deployment(args.muxrt, args.graph, args.output, greedy=True, **options)
    else:
        denoiser_plan.build_deployment(
            args.muxrt, args.base, args.checkpoint, args.graph, args.output,
            views=True, observation=json.loads(args.observations.read_bytes()),
            minimum_bytes=4194304, **options)


def verify(args):
    report = json.loads(args.report.read_bytes())
    if args.control:
        result = check_mixed_graphs.compare_control(report, json.loads(args.control.read_bytes()))
    else:
        result = check_mixed_graphs.verify(report, require_stream=True, require_feedback=args.feedback)
    with Path(sys.argv[0]).open("rb") as stream:
        identity = hashlib.file_digest(stream, "sha256").hexdigest()
    if report.get("optimizer_sha256") != identity:
        raise ValueError("report did not use this optimizer executable")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("decoder", "denoiser"):
        cmd = commands.add_parser(name+"-v1", allow_abbrev=False)
        cmd.set_defaults(task=name, run=deploy)
        for key in ("muxrt", "graph", "output"):
            cmd.add_argument("--"+key, type=Path, required=True)
        if name == "denoiser":
            for key in ("base", "checkpoint", "observations"):
                cmd.add_argument("--"+key, type=Path, required=True)
        cmd.add_argument("--feedback", action="store_true")
    cmd = commands.add_parser("verify-v1", allow_abbrev=False)
    cmd.set_defaults(run=verify)
    cmd.add_argument("report", type=Path)
    cmd.add_argument("--feedback", action="store_true")
    cmd.add_argument("--control", type=Path)
    args = parser.parse_args()
    try:
        args.run(args)
    except (KeyError, ValueError, TypeError, OSError, IndexError) as exc:
        parser.error(str(exc))
