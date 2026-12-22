"""Shared measurement, identity checks and atomic graph publication."""
from functools import partial
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from .prefix import graph_command
from . import check_panel
from .artifacts import WeightDigests, check_libraries, library_files, sha
from .prefix import graph_digest
from .select_regions import DEFAULT_SPEEDUP, check_speedup, select, speedup_argument


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    return sha(path)


def measure_installed(host, folders, panels, repeats, *, decoder=False, scheduler=None, matrix=False, top_scores=False, check_prompts=None, generated=17):
    """Request raw measurements from the same installation used to build the candidates."""
    if (matrix and not scheduler) or (decoder and scheduler) or (top_scores and not decoder):
        raise ValueError("choose one graph comparison mode")
    command = [*graph_command(host), "--measure", "--base", folders["original"],
               "--repeats", str(repeats)]
    for name, folder in folders.items():
        if name != "original":
            command.extend(["--candidate", name, folder])
    if scheduler:
        command.extend(["--matrix-bursts" if matrix else "--bursts", scheduler])
    elif decoder:
        command.append("--decoder")
        if generated != 17:
            command.extend(["--generated", str(generated)])
        if top_scores:
            command.append("--top-scores")
    with tempfile.TemporaryDirectory() as tmp:
        if check_prompts is not None:
            path = Path(tmp)/"checks.json"
            save(path, check_prompts)
            command.extend(["--check-prompts", path])
        for key in ("screen", "holdout"):
            path = Path(tmp)/(key+".json")
            save(path, panels[key])
            command.extend(["--"+key, path])
        return json.loads(subprocess.check_output(command))


def measurement_argument(parser):
    speedup_argument(parser)
    parser.add_argument("--measure", metavar="MODULE:FUNCTION",
                        help="override the installed MuxRT measurement command with a trusted local callback")


def measurement(spec):
    from .strategies import load
    return load(spec) if spec else measure_installed


def publish(host, bases, candidates, output, panels, measure, budget, repeats, selector, *,
            qualify, confirm, schema, scheduler=None, plan_trials=None, min_speedup=DEFAULT_SPEEDUP,
            require_top_scores=False, check_prompts=None, retain_repeats=None, protect_graph=None, generated=17):
    check_speedup(min_speedup)
    decoder = schema == "decoder-replay-v1"
    if decoder and generated != 17:
        measure = partial(measure, generated=generated)
    if check_prompts is not None:
        check_ids = check_panel.identities(check_prompts, graph_digest)
        require_top_scores = True
        measure = partial(measure, check_prompts=check_prompts)
    if require_top_scores:
        if schema != "decoder-replay-v1":
            raise ValueError("ranked scores require single-stream decoder plans")
        schema = "decoder-replay-v2" if check_prompts is None else check_panel.schema(check_ids)
        measure = partial(measure, top_scores=True)
    if type(budget) is not int or budget < 1 or type(repeats) is not int or repeats < 7:
        raise ValueError("expected a positive session budget and at least seven repetitions")
    names = [entry[0] for entry in candidates]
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
            if check_prompts is not None and report.get("check_cases") != check_ids:
                raise ValueError("different first-token check prompts or continuation lengths")
            if (decoder and report.get("generated") != generated):
                raise ValueError("unexpected decoder generation length")
            if (report["schema"] != schema or report.get("scheduler") != scheduler
                    or set(report["artifacts"]) != set(group)
                    or report["repeats"] != repeats or report["host_sha256"] != sha(host)
                    or report["cases"] != {k: list(map(graph_digest, rows)) for k, rows in panels.items()}):
                raise ValueError("unexpected measurement inputs")
            # Never carry digests across measurement callbacks.
            weight_hash = WeightDigests()
            for name, folder in group.items():
                item = report["artifacts"][name]
                package = folder/"package"
                if scheduler and item.get("deployment_sha256") != sha(folder/"deploy.json"):
                    raise ValueError("missing or changed scheduler binding")
                profile = json.loads((folder/"deploy.json").read_bytes()).get("direct_stream")
                if profile is not None and not any("runtime" in row for row in report["runs"]):
                    raise ValueError("stream competition requires observed CPU placement")
                if profile != item.get("direct_stream"):
                    raise ValueError("different measured stream profile")
                if require_top_scores:
                    manifest = json.loads((package/"muxrt_model.json").read_bytes())
                    graph = manifest["targets"]["cuda"]["worker_options"]["graph"]
                    if report.get("vocabulary") != graph["nodes"][-1]["shape"][1]:
                        raise ValueError("different score vocabulary")
                check_libraries(package, item)
                if (item["manifest_sha256"] != sha(package/"muxrt_model.json")
                        or item["weights_sha256"] != weight_hash(package/"weights.bin")
                        or item["worker_sha256"] != sha(package/"worker")):
                    raise ValueError("unexpected measured artifact")
            hashes.append(save(evidence/f"run-{i}.json", report))
            reports.append(report)
        policy = select(reports[0], budget, selector, repeats=reports[1:], min_speedup=min_speedup,
                        protect_graph=protect_graph)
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
            files = ["muxrt_model.json", "worker", "weights.bin"]
            files.extend(library_files(reports[0]["artifacts"]["original"]))
            for name in files:
                shutil.copy2(winner/"package"/name, staged/"package"/name)
        else:
            winner.rename(staged)
        if plan_trials is not None:
            save(evidence/"trials.json", plan_trials)
            save(staged/"prefix-plan.json", plan_trials["plans"][policy["selected"]])
        evidence.rename(staged/"competition")
        command = [*graph_command(host), "--select", staged/"competition/policy.json",
                   staged, "--max-session-mib", str(budget)]
        # Verify a grouped deployment without inheriting any scheduler override.
        env = ({k: v for k, v in os.environ.items() if k not in ("MUXRT_POLICY", "EDGE_POLICY")}
               if scheduler else None)
        chosen = subprocess.check_output(command, text=True, timeout=180, env=env).strip()
        if Path(chosen).resolve() != (staged/"deploy.json").resolve():
            raise ValueError("unexpected selected deployment")
        expected = next(row["outputs"] for row in reports[0]["runs"]
                        if row["name"] == "original" and row["panel"] == "holdout")
        confirm(host, staged, panels["holdout"], expected)
        if retain_repeats is not None:
            # Only independent captures have additional artifacts. Repeating
            # one measurement does not create another deployment.
            retain_repeats([group[policy["selected"]] for group in groups[1:]])
        staged.rename(output)
    return dict(selected=policy["selected"], rejected=rejected)
