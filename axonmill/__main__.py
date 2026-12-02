import argparse
from pathlib import Path
from .source import acquire
from .search import DEFAULT_MAX_MEAN_KL


def main():
    parser = argparse.ArgumentParser(prog="axonmill")
    commands = parser.add_subparsers(dest="command", required=True)
    from . import catalog_cli

    catalog_cli.register(commands)
    family = commands.add_parser(
        "family-plan", help="Check the rotary/folded text recipes without loading weights"
    )
    family.add_argument("checkpoint", type=Path)
    p = commands.add_parser("acquire")
    p.add_argument("weights", type=Path)
    p.add_argument("--hub", required=True)
    p.add_argument("--revision", default="main")
    p.add_argument("--output", type=Path, required=True)
    opt = commands.add_parser("optimize")
    opt.add_argument("weights", type=Path)
    opt.add_argument("--hub", required=True)
    opt.add_argument("--revision", default="main")
    opt.add_argument("--settings", type=Path, required=True)
    opt.add_argument("--workspace", type=Path, required=True)
    opt.add_argument("--output", type=Path, required=True)
    opt.add_argument(
        "--prepared", type=Path, help="Previously acquired, pinned source directory"
    )
    opt.add_argument(
        "--screen-only",
        action="store_true",
        help="Export a provisional screening result without full-bank qualification",
    )
    report = commands.add_parser("report")
    report.add_argument("path", type=Path, help="RSI evaluation/report.json")
    report.add_argument("--max-mean-kl", type=float, default=DEFAULT_MAX_MEAN_KL)
    status = commands.add_parser("status")
    status.add_argument("full_bank_directory", type=Path)
    study = commands.add_parser(
        "kernel-study",
        help="Measure and rank fixed kernel strategies on an existing experiment",
    )
    study.add_argument("workspace", type=Path)
    study.add_argument("--prepared", type=Path, required=True)
    args = parser.parse_args()
    if args.command in ("catalog", "catalog-export", "history", "release", "run"):
        return catalog_cli.dispatch(args)
    if args.command == "family-plan":
        import json
        from .family_transfer import checkpoint_plan, projection_plan

        model, tensors = checkpoint_plan(args.checkpoint)
        print(json.dumps(dict(model=model, checked_projections=len(tensors),
                              fit_projections=projection_plan(model)), indent=2))
        return
    if args.command == "kernel-study":
        import json
        from .kernel_study import compare

        print(json.dumps(compare(args.workspace, args.prepared), indent=2))
        return
    if args.command == "status":
        import json
        from .progress import progress

        print(json.dumps(progress(args.full_bank_directory), indent=2))
        return
    if args.command == "report":
        from .report import read_report

        print(read_report(args.path, args.max_mean_kl))
        return
    if args.command == "optimize":
        import json
        import os
        from .controller import optimize

        settings = json.loads(os.path.expandvars(args.settings.read_text()))
        work = args.workspace.resolve()
        settings.setdefault("cache", str(work / "cache"))
        result = optimize(
            settings,
            args.weights.absolute(),
            args.hub,
            args.revision,
            work,
            args.output.resolve() if args.screen_only else work / "screened-package",
            args.prepared.resolve() if args.prepared else None,
        )
        if not args.screen_only:
            from .qualification import publish

            result = publish(work, args.output.resolve(), work / "full-bank")
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in (
                        "model",
                        "qualified",
                        "attempted",
                        "search_stop",
                        "output",
                    )
                },
                indent=2,
            )
        )
        return
    if args.command == "acquire":
        acquire(args.weights, args.hub, args.revision, args.output)


if __name__ == "__main__":
    main()
