"""User-facing catalog, historical results and model/device run entry points."""

import fcntl
import json
import os
from pathlib import Path
from tempfile import mkdtemp

from .catalog import DEFAULT, PROFILES, cuda_target, plan, record


def register(commands):
    p = commands.add_parser(
        "catalog",
        help="List persistent strategies or inspect compatibility for a prepared model",
    )
    p.add_argument("--file", type=Path, default=DEFAULT)
    p.add_argument("--prepared", type=Path)
    p.add_argument("--device")
    h = commands.add_parser("history", help="List target-scoped catalog run receipts")
    h.add_argument("runs", type=Path)
    run = commands.add_parser(
        "run", help="Measure the strategy catalog for a new model and CUDA device"
    )
    run.add_argument("weights", type=Path)
    run.add_argument("--hub", required=True)
    run.add_argument("--revision", default="main")
    run.add_argument("--runs", type=Path, required=True)
    run.add_argument("--output", type=Path)
    run.add_argument("--prepared", type=Path)
    run.add_argument("--settings", type=Path, default=PROFILES / "cuda-text.json")
    run.add_argument("--catalog", type=Path, default=DEFAULT)
    run.add_argument(
        "--device",
        help="NVIDIA GPU index or UUID; defaults to the first visible device",
    )
    run.add_argument(
        "--only", action="append", help="Measure only this named strategy (repeatable)"
    )
    run.add_argument("--include-pruning", action="store_true")
    run.add_argument("--screen-only", action="store_true")


def dispatch(args):
    if args.command == "catalog":
        content = (
            plan(args.prepared, cuda_target(args.device), args.file)
            if args.prepared
            else json.loads(args.file.read_text())
        )
        print(json.dumps(content, indent=2))
        return
    if args.command == "history":
        for p in sorted(args.runs.glob("*/strategy-results.json")):
            rec = json.loads(p.read_text())
            print(
                json.dumps(
                    dict(
                        model=rec["model"],
                        revision=rec["source_revision"],
                        device=rec["target"]["uuid"],
                        screen_ranking=rec["screen_ranking"],
                        confirmation_ranking=rec.get("confirmed_ranking", []),
                        qualified=(
                            (rec.get("result") or {}).get("release")
                            or rec.get("result")
                            or {}
                        ).get("qualified"),
                        decision=(rec.get("result") or {}).get("stage", "screen"),
                        receipt=str(p.resolve()),
                    )
                )
            )
        return
    from .controller import optimize
    from .qualification import publish

    target = cuda_target(args.device)
    os.environ["CUDA_VISIBLE_DEVICES"] = target["uuid"]
    settings = json.loads(os.path.expandvars(args.settings.read_text()))
    for key in ("rsi", "muxrt", "worker_python"):
        if not Path(settings[key]).exists():
            raise ValueError(
                f"{key} must point to an installed dependency; see docs/catalog.md"
            )
    settings.update(
        target=target,
        catalog_file=str(args.catalog.resolve()),
        include_pruning=args.include_pruning,
        only_strategies=args.only,
    )
    pair = max(1, int(target["memory_mib"] * 0.40))
    single = max(1, int(target["memory_mib"] * 0.83))
    settings.setdefault("score_pair_grant_mib", pair)
    settings.setdefault("throughput_grant_mib", single)
    settings.setdefault("serial_grant_mib", single)
    settings.setdefault("outside_pool_mib", min(1280, target["memory_mib"] // 16))
    settings.setdefault(
        "budgets",
        dict(
            resident_mib={"$device": pair * 7 // 10, "cpu:0": 4096},
            work_mib={"$device": pair - pair * 7 // 10 - 128},
            session_mib={"$device": 128},
        ),
    )
    runs = args.runs.resolve()
    runs.mkdir(parents=True, exist_ok=True)
    work = Path(mkdtemp(prefix="run-", dir=runs))
    settings.setdefault("cache", str(work / "cache"))
    output = (args.output or work / "package").resolve()
    print(f"Workspace {work}", flush=True)
    with (runs / (target["uuid"] + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = optimize(
            settings,
            args.weights.resolve(),
            args.hub,
            args.revision,
            work,
            output if args.screen_only else work / "screened-package",
            args.prepared.resolve() if args.prepared else None,
        )
        if not args.screen_only:
            release = publish(work, output, work / "full-bank")
            record(
                work,
                json.loads((work / "trials.json").read_text()),
                {**result, "release": release, "stage": "release"},
            )
    print(
        json.dumps(
            dict(
                workspace=str(work),
                package=str(output),
                receipt=str(work / "strategy-results.json"),
            ),
            indent=2,
        )
    )
