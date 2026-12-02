"""Run a bounded, resumable hardware search and export the independently confirmed release."""

import fcntl
from importlib import import_module
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from .measure import evaluate
from .package import emit, package_hashes
from .panels import emit_panel
from .search import DEFAULT_MAX_MEAN_KL, accepts, identity, metrics, propose, speed_metrics, speed_passes
from .source import acquire, digest


def save(path, value):
    stage = path.with_suffix(".tmp")
    stage.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    stage.replace(path)


def git(path):
    return subprocess.check_output(
        ["git", "-C", path, "rev-parse", "HEAD"], text=True
    ).strip()


def export(package, output, result):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "package"
        # The deployment owns these files independently of both the input and the run.
        shutil.copytree(package, stage)
        manifest = json.loads((stage / "muxrt_model.json").read_text())
        manifest["model"] = result["model"]
        recipe = json.loads((stage / "recipe.json").read_text())
        requirements = manifest["targets"]["cuda"]["requires"]
        for binding in recipe["bindings"]:
            if (target := binding.get("sm")) and target not in requirements:
                requirements.append(target)
        save(stage / "muxrt_model.json", manifest)
        result["package_sha256"] = package_hashes(stage)
        stage.rename(output)


def measure_candidate(work, experiment, base, candidate, name, phase, fidelity_files):
    from time import time_ns

    directory = work / "measurements" / phase / name
    report = directory / "evaluation/report.json"
    panel = experiment["panels"][phase]
    fixtures = {label: digest(item["path"]) for label, item in panel.get("datasets", {}).items()}
    if fixtures != experiment["panel_hashes"][phase]:
        raise ValueError("speed fixtures differ from the frozen experiment")
    inputs = {
        "packages": {
            k: package_hashes(v) for k, v in (("base", base), ("candidate", candidate))
        },
        "panel": panel,
        "fixtures": fixtures,
        "environment": experiment["environment"],
    }
    stamp = directory / "speed-inputs.json"
    reuse = (
        stamp.is_file()
        and json.loads(stamp.read_text()) == inputs
        and (directory / "instances.json").exists()
        and report.is_file()
    )
    if not reuse:
        if directory.exists():
            directory.rename(directory.with_name(name + f"-attempt-{time_ns()}"))
        evaluate(experiment["settings"], base, candidate, panel, directory)
        save(stamp, inputs)
    measured = json.loads(report.read_text())
    # Refuse to rank a partial matrix or silently overwrite duplicate measurements.
    actual = [
        (label, row["batch_size"])
        for label, section in measured["tasks"]["speed"].items()
        for row in section["metrics"]
    ]
    expected = [(label, b) for label in panel["speed_sets"] for b in panel["batches"]]
    if sorted(actual) != sorted(expected):
        raise ValueError(
            "speed report does not cover the configured dataset/batch pairs"
        )
    quality = None
    if fidelity_files:
        policy = experiment["settings"].get("policy", {})
        if phase == "search" and name != "self" and policy.get("screen_speed_first", False):
            speed = speed_metrics(measured)
            if not speed_passes(speed, policy):
                return {**speed, "quality_status": "skipped_after_speed_rejection"}
        from .fidelity import evaluate_panel

        quality = evaluate_panel(
            experiment, base, candidate, fidelity_files[phase], directory / "fidelity"
        )
    return metrics(measured, quality)


def optimize(settings, weights, hub, revision, work, output, prepared=None):
    work.mkdir(parents=True, exist_ok=True)
    with (work / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return locked(settings, weights, hub, revision, work, output, prepared)


def locked(settings, weights, hub, revision, work, output, prepared):
    source = prepared or work / "source"
    if not source.exists():
        with TemporaryDirectory(dir=work) as tmp:
            stage = Path(tmp) / "source"
            acquire(weights, hub, revision, stage)
            stage.rename(source)
    info = json.loads((source / "source.json").read_text())
    if info["hub"] != hub:
        raise ValueError("workspace has a different source repository")
    if revision not in ("main", info["hub_revision"], info.get("requested_revision")):
        raise ValueError("workspace has a different source revision")
    entry = info.get("architecture_path", "architecture.py")
    if digest(source / entry) != info["source_sha256"]:
        raise ValueError("architecture source digest changed")
    folder = weights if weights.is_dir() else weights.parent
    index = folder / "model.safetensors.index.json"
    if index.exists():
        requested = set(json.loads(index.read_text())["weight_map"].values())
        if (weights.is_file() and weights.name not in requested) or requested != set(
            info["weights_sha256"]
        ):
            raise ValueError("checkpoint index differs from the prepared source")
        shards = {name: folder / name for name in requested}
    else:
        paths = [weights] if weights.is_file() else list(folder.glob("*.safetensors"))
        if len(paths) != 1 or set(info["weights_sha256"]) != {"model.safetensors"}:
            raise ValueError("checkpoint does not match the prepared source")
        shards = {"model.safetensors": paths[0]}
    for name, sha in info["weights_sha256"].items():
        if (
            not shards[name].samefile(source / "checkpoint" / name)
            and digest(shards[name]) != sha
        ):
            raise ValueError(f"requested weight digest differs: {name}")
        if digest(source / "checkpoint" / name) != sha:
            raise ValueError(f"source weight digest changed: {name}")
    if "catalog_file" in settings:
        from .catalog import plan
        from .portable_speed import render

        settings = dict(settings)
        settings["catalog_plan"] = plan(
            source,
            settings["target"],
            Path(settings["catalog_file"]),
            settings.get("include_pruning", False),
            settings.get("only_strategies"),
            check_tools=True,
        )
        settings["proposer"] = "axonmill.catalog:proposals"
        settings["max_trials"] = len(settings["catalog_plan"]["strategies"])
        settings["rendered_speed"] = list(
            render(source / "checkpoint", work / "panels")
        )
    panels = (
        json.loads(Path(settings["panels_file"]).read_text())
        if settings.get("panels_file")
        else emit_panel(
            Path(settings["rsi"]),
            work / "panels",
            settings.get("speed_offset", 0),
            settings.get("speed_batches"),
            settings.get("rendered_speed"),
        )
    )
    if "catalog_plan" in settings:
        from .hardware_profile import collect

        settings["hardware_profile"] = collect(work, settings, source, panels)
    panel_hashes = {
        phase: {k: digest(v["path"]) for k, v in panel["datasets"].items()}
        for phase, panel in panels.items()
    }
    env = dict(
        hardware=subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=uuid,name,driver_version,compute_cap,memory.total",
                "--format=csv,noheader,nounits",
                *(["-i", settings["target"]["uuid"]] if "target" in settings else []),
            ],
            text=True,
        ).strip(),
        evaluator=git(settings["rsi"]),
        muxrt_sha256=digest(settings["muxrt"]),
        worker_python_sha256=digest(settings["worker_python"]),
    )
    identity_data = dict(
        source=info,
        panels=panels,
        panel_hashes=panel_hashes,
        settings=settings,
        environment=env,
        optimizer=git(Path(__file__).parent),
    )
    fidelity_files = None
    if settings.get("fidelity_panel"):
        from .fidelity import prepare

        if settings["fidelity_panel"] != "v1":
            raise ValueError("unsupported fidelity panel version")
        fidelity_files = prepare(
            Path(settings["rsi"]), source / "checkpoint", work / "fidelity-panels"
        )
        identity_data["fidelity_sha256"] = digest(
            work / "fidelity-panels/manifest.json"
        )
    stamp = work / "experiment.json"
    if stamp.exists() and json.loads(stamp.read_text()) != identity_data:
        raise ValueError("run inputs or tools changed; use a fresh workspace")
    save(stamp, identity_data)

    def record(trials, result=None):
        if "catalog_plan" in settings:
            from .catalog import record as record_catalog

            record_catalog(work, trials, result)

    record({})
    policy = settings.get("policy", {})
    space = propose
    if plugin := settings.get("proposer"):
        module, symbol = plugin.split(":")
        space = getattr(import_module(module), symbol)

    def package(name, stages):
        dest = work / "packages" / name
        if not dest.exists():
            emit(
                source,
                dest,
                name,
                stages,
                context=settings.get("context", 4096),
                max_batch=settings.get("max_batch", 1),
                budgets=settings.get("budgets"),
                attention=settings.get("reference_attention", "auto"),
            )
        return dest

    base = package("base", [])
    self_model = package("self", [])

    def measure(name, candidate, phase):
        return measure_candidate(
            work, identity_data, base, candidate, name, phase, fidelity_files
        )

    baseline = measure("self", self_model, "search")
    if baseline["mean_kl"] > policy.get("max_mean_kl", DEFAULT_MAX_MEAN_KL):
        raise RuntimeError("reference self-replay already exceeds the quality ceiling")
    done = {}
    winner = []
    best = 1.0
    trace = []
    rounds = 0
    reason = "neighborhood_exhausted"
    while True:
        moves = space(winner, set(done), settings)
        if not moves:
            break
        rounds += 1
        chosen = winner
        score = best
        attempted_before = len(done)
        for recipe in moves:
            key = identity(recipe)
            if key in done:
                continue
            if len(done) >= settings.get("max_trials", 64):
                reason = "trial_budget"
                break
            try:
                candidate = package(key, recipe)
                measured = measure(key, candidate, "search")
            except (
                subprocess.CalledProcessError,
                ImportError,
                RuntimeError,
                ValueError,
                OSError,
            ) as exc:
                done[key] = dict(
                    recipe=recipe, error=str(exc), eligible=False, round=rounds
                )
                save(work / "trials.json", done)
                record(done)
                continue
            ok = accepts(measured, baseline, policy)
            done[key] = dict(recipe=recipe, metrics=measured, eligible=ok, round=rounds)
            save(work / "trials.json", done)
            record(done)
            if (
                ok
                and measured["objective"] > score
                and measured["objective"]
                >= best * (1 + policy.get("min_increment", 0.015))
            ):
                chosen, score = recipe, measured["objective"]
        trace.append(
            dict(round=rounds, incumbent=winner, selected=chosen, objective=score)
        )
        unchanged = chosen == winner
        winner, best = chosen, score
        if reason == "trial_budget" or len(done) == attempted_before:
            break
        if unchanged:
            # If all seeds failed, a proposer may still offer neighbors of the base.
            if winner or not any(
                identity(r) not in done for r in space(winner, set(done), settings)
            ):
                break
    if any("error" in row for row in done.values()):
        reason = "incomplete_trials"
    if "catalog_plan" in settings and reason == "neighborhood_exhausted":
        reason = "catalog_exhausted"
    final_base = (
        measure("self", self_model, "confirm")
        if "catalog_plan" not in settings or any(v["eligible"] for v in done.values())
        else None
    )
    if final_base and final_base["mean_kl"] > policy.get(
        "max_mean_kl", DEFAULT_MAX_MEAN_KL
    ):
        raise RuntimeError("confirmation self-replay exceeds the quality ceiling")
    confirmations = {}
    if "catalog_plan" in settings:
        eligible = sorted(
            (v for v in done.values() if v["eligible"]),
            key=lambda v: (-v["metrics"]["objective"], identity(v["recipe"])),
        )
        finalists = []
        for trial in eligible:
            recipe = trial["recipe"]
            key = identity(recipe)
            try:
                measured = measure(key, package(key, recipe), "confirm")
                passed = accepts(measured, final_base, policy)
                confirmations[key] = dict(metrics=measured, eligible=passed)
                if passed:
                    finalists.append((measured["objective"], key, recipe, measured))
            except (
                subprocess.CalledProcessError,
                RuntimeError,
                ValueError,
                OSError,
            ) as exc:
                confirmations[key] = dict(error=str(exc), eligible=False)
        finalists.sort(key=lambda v: (-v[0], v[1]))
        qualified = bool(finalists)
        winner, final = (
            (finalists[0][2], finalists[0][3]) if finalists else ([], final_base)
        )
        key = identity(winner)
    else:
        key = identity(winner)
        final = measure(key, package(key, winner), "confirm") if winner else final_base
        qualified = bool(winner) and accepts(final, final_base, policy)
    selected = package(key, winner) if qualified else base
    result = dict(
        model=settings.get("model", info["hub"].split("/")[-1]),
        search_stop=reason,
        search_rounds=trace,
        attempted=len(done),
        search_winner=winner,
        qualified=qualified,
        release_recipe=winner if qualified else [],
        confirmation=final,
        calibration=dict(search=baseline, confirmation=final_base),
        policy=policy,
        output=str(output),
    )
    if "catalog_plan" in settings:
        result["confirmations"] = confirmations
        record(done, result)
        save(work / "trials.json", done)
    if output.exists() and (work / "result.json").exists():
        old = json.loads((work / "result.json").read_text())
        if all(old.get(k) == v for k, v in result.items()) and all(
            digest(output / k) == v for k, v in old["package_sha256"].items()
        ):
            return old
    export(selected, output, result)
    save(work / "result.json", result)
    return result
