"""Compare fixed kernel strategies within the same MuxRT experiment."""

import fcntl
from pathlib import Path
import subprocess

from .campaign import load
from .controller import git, measure_candidate, save
from .fidelity import prepare
from .package import emit
from .search import accepts, identity
from .source import digest

MATRIX = Path(__file__).resolve().parents[1] / "profiles/kernel-study.json"


def compare(work, source):
    work, source = work.resolve(), source.resolve()
    with (work / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return compare_locked(work, source)


def compare_locked(work, source):
    experiment = load(work / "experiment.json")
    settings = experiment["settings"]
    if settings.get("fidelity_panel") != "v1":
        raise ValueError("the kernel study requires fixed fidelity panel v1")
    if load(source / "source.json") != experiment["source"]:
        raise ValueError("prepared source differs from the experiment")
    source_files = dict(experiment["source"]["weights_sha256"])
    for name, expected in source_files.items():
        if digest(source / "checkpoint" / name) != expected:
            raise ValueError(f"prepared source weight changed: {name}")
    if (
        digest(
            source / experiment["source"].get("architecture_path", "architecture.py")
        )
        != experiment["source"]["source_sha256"]
    ):
        raise ValueError("prepared architecture changed")
    hardware = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=uuid,name,driver_version,compute_cap,memory.total",
            "--format=csv,noheader,nounits",
            *(["-i", settings["target"]["uuid"]] if "target" in settings else []),
        ],
        text=True,
    ).strip()
    env = experiment["environment"]
    if (
        hardware != env["hardware"]
        or digest(settings["muxrt"]) != env["muxrt_sha256"]
        or digest(settings["worker_python"]) != env["worker_python_sha256"]
        or git(settings["rsi"]) != env["evaluator"]
    ):
        raise ValueError("measurement environment differs from the experiment")
    directory = work / "kernel-study"
    directory.mkdir(exist_ok=True)
    matrix = load(MATRIX)
    base = work / "packages/base"
    fixtures = prepare(
        Path(settings["rsi"]), base / "checkpoint", work / "fidelity-panels"
    )
    if digest(work / "fidelity-panels/manifest.json") != experiment["fidelity_sha256"]:
        raise ValueError("fidelity manifest differs from the experiment")
    for phase, panel in experiment["panels"].items():
        if any(
            digest(v["path"]) != experiment["panel_hashes"][phase][k]
            for k, v in panel["datasets"].items()
        ):
            raise ValueError("throughput fixtures differ from the experiment")
    trials = load(work / "trials.json")
    policy = settings["policy"]
    result = dict(
        hardware=hardware,
        model=experiment["source"]["hub"],
        reference=matrix["reference"],
        matrix_sha256=digest(MATRIX),
        fidelity_sha256=experiment["fidelity_sha256"],
        upstream_reference=matrix["upstream_reference"],
        policy=policy,
        strategies={},
        confirmed_winner=None,
    )
    receipt = directory / "comparison.json"

    def measure(name, recipe, phase):
        key = identity(recipe)
        package = work / "packages" / key
        measured = trials.get(key)
        if measured and measured["recipe"] != recipe:
            raise ValueError("recipe ID collision")
        if not package.exists():
            emit(
                source,
                package,
                key,
                recipe,
                settings["context"],
                settings["max_batch"],
                settings.get("budgets"),
                settings["reference_attention"],
            )
        if load(package / "recipe.json")["stages"] != recipe:
            raise ValueError(f"wrong package for {name}")
        values = measure_candidate(
            work, experiment, base, package, key, phase, fixtures
        )
        raw = load(work / "measurements" / phase / key / "evaluation/report.json")
        values["cases"] = [
            dict(
                dataset=dataset,
                batch=row["batch_size"],
                prefill_tok_s={
                    r: row[r]["prefill_tok_s"] for r in ("base", "candidate")
                },
                decode_tok_s={r: row[r]["decode_tok_s"] for r in ("base", "candidate")},
            )
            for dataset, task in raw["tasks"]["speed"].items()
            for row in task["metrics"]
        ]
        return values

    for name, recipe in matrix["strategies"].items():
        row = dict(recipe=identity(recipe), eligible=False)
        result["strategies"][name] = row
        try:
            row["screen"] = measure(name, recipe, "search")
            row["eligible"] = accepts(row["screen"], {}, policy)
        except (RuntimeError, subprocess.CalledProcessError) as exc:
            row["error"] = str(exc)
        save(receipt, result)
    ranked = sorted(
        (k for k, v in result["strategies"].items() if v["eligible"]),
        key=lambda k: (-result["strategies"][k]["screen"]["objective"], k),
    )
    for name in ranked:
        row = result["strategies"][name]
        try:
            row["confirmation"] = measure(name, matrix["strategies"][name], "confirm")
        except (RuntimeError, subprocess.CalledProcessError) as exc:
            row["error"] = str(exc)
        save(receipt, result)
    finalists = sorted(
        (
            k
            for k in ranked
            if "confirmation" in result["strategies"][k]
            and accepts(result["strategies"][k]["confirmation"], {}, policy)
        ),
        key=lambda k: (-result["strategies"][k]["confirmation"]["objective"], k),
    )
    result["confirmed_winner"] = finalists[0] if finalists else None
    result["status"] = (
        "partial"
        if any("error" in row for row in result["strategies"].values())
        else "confirmation_passed"
        if finalists
        else "no_confirmed_speedup"
    )
    save(receipt, result)
    return result
