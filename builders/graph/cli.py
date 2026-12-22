import argparse
import sys
import json
from pathlib import Path
from .ir import apply_plan, inspect_plan, inspect_plans, stage_plans, stage_widths
from .frontends import LOADERS


def main(worker=None):
    if sys.argv[1:2] == ["--group"]:
        from .group import main as package_group
        return package_group(worker)
    policies = ("For co-resident decoders use --group --help. For measurements use --measure --help or --measure-widths --help. For measured policies use axonmill-graph --muxrt HOST --route --help or "
                "axonmill-graph --muxrt HOST --select --help.") if worker else None
    parser = argparse.ArgumentParser(epilog=policies,
                                     prog="axonmill-graph --muxrt HOST" if worker else None, allow_abbrev=False,
                                     description="Build a native MuxRT graph package")
    parser.add_argument("source", type=Path, help=".pt2, .onnx or unplanned base directory with --plan")
    parser.add_argument("destination", type=Path)
    if worker is None:
        parser.add_argument("--worker", type=Path, help="trusted native executable run during packaging")
    parser.add_argument("--bindings", type=Path, help="explicit matrix-bindings-v1 for custom calls")
    parser.add_argument("--extra-library", type=Path, action="append", default=[],
                        help="additional trusted libraries in slot order for --bindings")
    parser.add_argument("--retained-library", type=Path, action="append", default=[],
                        help="other trusted libraries in slot order for a multi-library region plan")
    parser.add_argument("--operator-library", type=Path,
                        help="trusted CUDA graph_ops.so executed during inspection with a region --plan or --bindings")
    inspect = parser.add_mutually_exclusive_group()
    inspect.add_argument("--prepare-ir", action="store_true",
                         help="export logical graph data and inspect target capabilities without deploying")
    inspect.add_argument("--export-ir", action="store_true",
                         help="write a data-only bf16-graph-v1 directory without a worker")
    inspect.add_argument("--inspect-source", action="store_true",
                         help="write normalized graph and live BF16 weight digests without a deployment")
    inspect.add_argument("--stage-widths", type=int, nargs="+", metavar="WIDTH",
                         help="stage one plan at ordered batch widths with fixed --max-sessions")
    inspect.add_argument("--stage-plans", action="store_true",
                         help="stage a private ordered group of trials with shared weights")
    inspect.add_argument("--inspect-plans", action="store_true",
                         help="inspect an ordered JSON list of plans against one weight revision")
    inspect.add_argument("--inspect-plan", action="store_true",
                        help="write inspection JSON for a base and --plan without copying weights")
    parser.add_argument("--plan", type=Path, help="external prefix plan v1 for this graph and weights")
    parser.add_argument("--batch-size", type=int, default=1, help="maximum requests per execution step (1..8)")
    parser.add_argument("--max-sessions", type=int,
                        help="resident decoder sessions (batch size..64, defaults to batch size)")
    parser.add_argument("--row-range", type=int, nargs=2, metavar=("MIN", "MAX"),
                        help="bound a symbolic leading dimension of a BF16 matrix export")
    parser.add_argument("--max-iterations", type=int,
                        help="feed the output matrix into the next step, up to this many iterations")
    args = parser.parse_args()
    if not worker and not args.worker and not (args.export_ir or args.inspect_source):
        parser.error("--worker is required for native packaging or inspection")
    if (args.prepare_ir or args.export_ir or args.inspect_source) and (args.source.is_dir() or args.plan or args.operator_library or args.bindings
                                or args.row_range or args.max_iterations is not None or args.batch_size != 1):
        parser.error("source inspection and IR export require a plain Torch or ONNX export")
    if args.max_sessions is not None and (args.operator_library or not args.plan):
        parser.error("--max-sessions requires a decoder plan")
    if args.extra_library and not args.bindings:
        parser.error("--extra-library requires --bindings")
    if args.retained_library and not (args.source.is_dir() and args.operator_library and args.plan):
        parser.error("--retained-library requires a base, --plan and --operator-library")
    if args.max_iterations is not None and (args.source.is_dir() or args.plan):
        parser.error("--max-iterations requires a matrix export without a prefix plan")
    if args.row_range and (args.source.is_dir() or args.plan):
        parser.error("--row-range requires an export without a prefix plan")
    load = LOADERS.get(args.source.suffix)
    if args.stage_widths and (not args.plan or args.bindings or args.operator_library
                              or args.max_sessions is None or args.batch_size != 1):
        parser.error("--stage-widths requires --plan and --max-sessions without bindings or a batch override")
    if args.stage_plans and (not args.plan or args.bindings or args.operator_library):
        parser.error("--stage-plans requires --plan without operator bindings")
    if (args.inspect_plan or args.inspect_plans) and not args.source.is_dir():
        parser.error("plan inspection requires an unplanned base directory")
    if args.source.is_dir():
        if not args.plan:
            parser.error("base graph requires --plan")
        load = None
    elif not load:
        parser.error("expected .pt2, .onnx or base graph directory")
    try:
        plan = json.loads(args.plan.read_text()) if args.plan else None
        if args.plan and not (args.inspect_plans or args.stage_plans) and not isinstance(plan, dict):
            parser.error("expected a prefix plan object")
        options = dict(worker=worker or args.worker, plan=plan, batch_size=args.batch_size,
                       max_sessions=args.max_sessions)
        if args.export_ir or args.prepare_ir:
            load(args.source).export_ir(args.destination, inspect_worker=options["worker"] if args.prepare_ir else None)
        elif args.bindings:
            from .bindings import Bindings
            if not load or args.plan or not args.operator_library:
                parser.error("--bindings requires a source export and --operator-library without --plan")
            offer = json.loads(args.bindings.read_text())
            bindings = Bindings(args.source, offer)
            graph = load(args.source, row_range=args.row_range, bindings=bindings)
            bindings.check_live(graph)
            graph.package(args.destination, max_iterations=args.max_iterations,
                          native=([args.operator_library, *args.extra_library], offer), **options)
        elif args.operator_library:
            from .native import apply_regions
            if not args.source.is_dir() or args.inspect_plan or args.inspect_plans or args.stage_plans:
                parser.error("--operator-library requires a base directory and --plan")
            apply_regions(args.source, args.destination, options["worker"], plan, args.operator_library,
                          args.batch_size, retained=args.retained_library)
        elif args.stage_widths:
            stage_widths(load(args.source) if load else args.source, args.destination,
                         widths=args.stage_widths, max_sessions=args.max_sessions,
                         worker=options["worker"], plan=plan)
        elif args.stage_plans:
            stage_plans(load(args.source) if load else args.source, args.destination, options["worker"], plans=plan,
                        batch_size=args.batch_size, max_sessions=args.max_sessions)
        elif args.inspect_source or args.inspect_plan or args.inspect_plans:
            if args.inspect_source:
                graph = load(args.source)
                report = dict(schema="graph-source-v1", format=args.source.suffix[1:], **graph.identity())
            elif args.inspect_plans:
                report = inspect_plans(args.source, options["worker"], plans=plan, batch_size=args.batch_size,
                                    max_sessions=args.max_sessions)
            else:
                report = inspect_plan(args.source, **options)
            payload = json.dumps(report, sort_keys=True, allow_nan=False, separators=(",", ":"))
            with args.destination.open("x") as stream:
                stream.write(payload+"\n")
        elif load is None:
            apply_plan(args.source, args.destination, **options)
        else:
            load(args.source, row_range=args.row_range).package(
                args.destination, max_iterations=args.max_iterations, **options)
    except (ImportError, ValueError, OSError) as error:
        parser.error(str(error))
