"""Build independent native alternatives, measure survivors and publish one deployment."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from . import strategies
from .native_regions import build, replay, sha
from .prefix import graph_digest
from .select_regions import select


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    return sha(path)


def qualify(host, bases, candidates, screen, work):
    groups = [dict(original=base) for base in bases]
    seen, rejected = {}, {}
    for index, (name, library, provider) in enumerate(candidates):
        trial = work/str(index)
        try:
            receipts = [build(host, base, trial/str(i), library, None, screen, providers=[provider])
                        for i, base in enumerate(bases)]
        except (ValueError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            if isinstance(error, ValueError):
                rejected[name] = str(error)
            else:
                rejected[name] = type(error).__name__
            if trial.exists():
                shutil.rmtree(trial)
            continue
        if any(row != receipts[0] for row in receipts[1:]):
            raise ValueError("candidate differs across captures")
        key = graph_digest(receipts[0]["files"])
        if key in seen:
            rejected[name] = "duplicate of "+seen[key]
            shutil.rmtree(trial)
            continue
        seen[key] = name
        for i, group in enumerate(groups):
            group[name] = trial/str(i)
    return groups, rejected


def compete(host, bases, candidates, output, panels, measure, budget, repeats, selector=strategies.speed):
    names = [name for name, _, _ in candidates]
    if (not names or any(not name.strip() for name in names)
            or len(set(names+["original"])) != len(names)+1 or not bases):
        raise ValueError("expected bases and unique candidate names")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if any(output.resolve().is_relative_to(base.resolve()) for base in bases):
        raise ValueError("output must be outside input deployments")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        groups, rejected = qualify(host, bases, candidates, panels["screen"], root)
        if len(groups[0]) == 1:
            raise ValueError(f"no qualified alternatives, keep original: {rejected}")
        # With one capture take a second independent measurement.
        reports, hashes = [], []
        evidence = root/"evidence"
        evidence.mkdir()
        for i in range(max(2, len(groups))):
            group = groups[i % len(groups)]
            report = measure(host, group, panels, repeats)
            if (report["schema"] != "static-replay-v1" or set(report["artifacts"]) != set(group)
                    or report["repeats"] != repeats or report["host_sha256"] != sha(host)
                    or report["cases"] != {k: list(map(graph_digest, rows)) for k, rows in panels.items()}):
                raise ValueError("unexpected measurement inputs")
            for name, folder in group.items():
                item = report["artifacts"][name]
                package = folder/"package"
                if (item["manifest_sha256"] != sha(package/"muxrt_model.json")
                        or item["weights_sha256"] != sha(package/"weights.bin")
                        or item["worker_sha256"] != sha(package/"worker")
                        or item["library_sha256"] != (None if name == "original" else sha(package/"graph_ops.so"))):
                    raise ValueError("unexpected measured artifact")
            hashes.append(save(evidence/f"run-{i}.json", report))
            reports.append(report)
        policy = select(reports[0], budget, selector, repeats=reports[1:])
        policy.update(report_sha256=hashes[0], repeat_sha256=hashes[1:])
        save(evidence/"policy.json", policy)
        save(evidence/"rejected.json", rejected)
        winner = groups[0][policy["selected"]]
        staged = root/"publish"
        if winner == bases[0]:
            # Never copy old evidence, workspace caches or the staging tree itself.
            staged.mkdir()
            for name in ("deploy.json", "mapping.json"):
                shutil.copy2(winner/name, staged/name)
            (staged/"package").mkdir()
            for name in ("muxrt_model.json", "worker", "weights.bin"):
                shutil.copy2(winner/"package"/name, staged/"package"/name)
        else:
            winner.rename(staged)
        evidence.rename(staged/"competition")
        command = [host, "import", "--graph", "--select", staged/"competition/policy.json",
                   staged, "--max-session-mib", str(budget)]
        chosen = subprocess.check_output(command, text=True, timeout=180).strip()
        if Path(chosen).resolve() != (staged/"deploy.json").resolve():
            raise ValueError("unexpected selected deployment")
        if replay(host, staged, panels["holdout"]) != replay(host, bases[0], panels["holdout"]):
            raise ValueError("published deployment differs from control")
        staged.rename(output)
    return dict(selected=policy["selected"], rejected=rejected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("muxrt", "screen", "holdout", "output"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--base", type=Path, action="append", required=True)
    parser.add_argument("--candidate", nargs=3, action="append", required=True,
                        metavar=("NAME", "LIBRARY", "MODULE:PROVIDER"))
    parser.add_argument("--measure", required=True, metavar="MODULE:FUNCTION")
    parser.add_argument("--selector", metavar="MODULE:FUNCTION")
    parser.add_argument("--max-session-mib", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    candidates = [(name, Path(lib), strategies.load(spec)) for name, lib, spec in args.candidate]
    panels = {k: json.loads(getattr(args, k).read_bytes()) for k in ("screen", "holdout")}
    print(json.dumps(compete(args.muxrt, args.base, candidates, args.output, panels,
                             strategies.load(args.measure), args.max_session_mib, args.repeats,
                             strategies.load(args.selector) if args.selector else strategies.speed)))
