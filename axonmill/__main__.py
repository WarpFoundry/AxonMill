import argparse
from pathlib import Path
from .source import acquire
from .search import DEFAULT_MAX_MEAN_KL


def main():
    parser = argparse.ArgumentParser(prog="axonmill")
    commands = parser.add_subparsers(dest="command", required=True)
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
    report = commands.add_parser("report")
    report.add_argument("path", type=Path, help="RSI evaluation/report.json")
    report.add_argument("--max-mean-kl", type=float, default=DEFAULT_MAX_MEAN_KL)
    args = parser.parse_args()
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
            args.weights.resolve(),
            args.hub,
            args.revision,
            work,
            args.output.resolve(),
            args.prepared.resolve() if args.prepared else None,
        )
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
