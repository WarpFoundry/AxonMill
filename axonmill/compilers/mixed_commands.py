"""Optional commands included only in the full optimizer executable."""
import json
from pathlib import Path

from . import check_mixed_graphs
from .portable import deployment, verification


def denoiser(request, rows):
    """Test another layout alongside the trace-based incumbent."""
    if len(rows) == 1 and rows[0].session_mib > 0:
        from .denoiser_plan import compile_plan
        return "combined", compile_plan(request.base, views=True, nearest=True)


def build(args, options, custom):
    from . import denoiser_plan
    if not custom and not args.observations:
        raise ValueError("built-in denoiser requires --observations")
    if args.observations:
        options.update(views=True, observation=json.loads(args.observations.read_bytes()),
                       minimum_bytes=4194304)
    denoiser_plan.build_deployment(
        args.muxrt, args.base, args.checkpoint, args.graph, args.output, **options)


def check(args, report):
    if args.runtime_archive:
        check_mixed_graphs.verify_runtime_archive(report, args.runtime_archive)
    if args.control:
        return check_mixed_graphs.compare_control(report, json.loads(args.control.read_bytes()))
    return check_mixed_graphs.verify(report, require_stream=True, require_feedback=args.feedback)


def register(commands):
    cmd = deployment(commands, "denoiser", build, denoiser)
    for key in ("base", "checkpoint", "graph"):
        cmd.add_argument("--"+key, type=Path, required=True)
    cmd.add_argument("--observations", type=Path)
    cmd = verification(commands, "verify-v1", check, "optimizer_sha256")
    cmd.add_argument("--control", type=Path)
    cmd.add_argument("--runtime-archive", type=Path)
