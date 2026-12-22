"""Stage independent Torch and ONNX decoder imports with one selected plan."""
import json
from functools import partial
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from . import prefix, text_assets
from .artifacts import WeightDigests, sha
from .runtime_bundle import bundle


def child(module, *args):
    # Tokenization, export and parameter inspection need the build environment's
    # site packages. These entry points ignore PYTHONPATH and the caller's cwd.
    root = Path(__file__).resolve().parents[2]
    return [sys.executable, "-I", "-B", "-c",
            'import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); '
            'runpy.run_module("axonmill.compilers."+sys.argv.pop(1),run_name="__main__")',
            root, module, *args]


def audit(checkpoint, package, peer=None):
    command = child("check_weights", checkpoint, package)
    if peer is not None:
        command.extend(["--peer", peer])
    return json.loads(subprocess.check_output(command))


def from_checkpoint(host, checkpoint, output, *, planner, capacity, attention=None, **options):
    """Export once in the build environment, releasing Torch before import."""
    if type(capacity) is not int or capacity < 1:
        raise ValueError("checkpoint export requires a positive --capacity")
    return _publish(host, checkpoint, output, planner=planner, capacity=capacity,
                    attention=attention, sources=None, **options)


def from_exports(host, source, peer, assets, output, *, planner, **options):
    """Use trusted, independently exported graphs and a local text asset directory."""
    if peer is None:
        options["single"] = True
    return _publish(host, assets, output, planner=planner, sources=(source, peer),
                    capacity=None, attention=None, text=True, **options)


def _publish(host, checkpoint, output, *, planner, capacity, attention, sources, keep_exports=False,
             text=False, single=False, audit_weights=False, bundle_runtime=False, save_trials=None, **options):
    if sources and keep_exports:
        raise ValueError("supplied graphs remain at their original paths")
    if not checkpoint.is_dir():
        raise ValueError("expected a local checkpoint directory")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if save_trials is not None:
        if not bundle_runtime or options.get("measure_plans") is None:
            raise ValueError("--save-trials requires a measured runtime bundle")
        if save_trials.exists() or save_trials.is_symlink():
            raise FileExistsError(save_trials)
        if (save_trials.resolve().is_relative_to(output.resolve())
                or output.resolve().is_relative_to(save_trials.resolve())):
            raise ValueError("keep trial reports separate from the runtime")
    if bundle_runtime:
        if keep_exports:
            raise ValueError("--bundle-runtime excludes --keep-exports")
        single = text = True
    texts = options.pop("check_texts", None)
    if texts is not None:
        if not options.get("measure_plans") or "check_prompts" in options:
            raise ValueError("text checks require measured plans and a single panel")
        text = True
    profile = text_assets.settings(checkpoint) if text else None
    if texts is not None:
        options["check_prompts"] = json.loads(subprocess.check_output(
            child("text_assets", checkpoint, str(capacity) if capacity else "auto"), input=json.dumps(texts).encode()))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        exports = Path(tmp)/"exports"
        pair = Path(tmp)/"pair"
        if sources is None:
            command = child("export_decoder", checkpoint, exports, "--capacity", str(capacity))
            if attention:
                command.extend(["--attention", attention])
            subprocess.run(command, check=True)
            source, peer = exports/"decoder.onnx", exports/"decoder.pt2"
        else:
            source, peer = sources
        build(host, source, peer, pair, planner=planner, single=single, **options)
        if sources:
            primary = pair if single else pair/source.suffix[1:]
            text_assets.verify_graph(checkpoint, primary, options.get("check_prompts", ()))
        if audit_weights:
            report = audit(checkpoint, pair) if single else audit(checkpoint, pair/"onnx", pair/"pt2")
            (pair/"weight-audit.json").write_text(json.dumps(report, indent=2)+"\n")
        if profile:
            if profile != text_assets.settings(checkpoint):
                raise ValueError("text settings changed during export")
            for folder in ([pair] if single else [pair/"onnx", pair/"pt2"]):
                text_assets.install(checkpoint, folder, profile, sha(folder/"package/muxrt_model.json"))
        if bundle_runtime:
            receipt = json.loads((pair/"sources.json").read_bytes())
            if options.get("measure_plans") is not None:
                # Keep replay data in the temporary build tree. The runtime
                # only needs the winner and a record of where it was chosen.
                evidence = (pair/"competition").rename(Path(tmp)/"competition")
                policy = json.loads((evidence/"policy.json").read_bytes())
                if sources is None:
                    receipt["capture_attention"] = attention or "eager"
                receipt["tuning"] = {key: policy[key] for key in
                                     ("selected", "hardware", "max_session_mib")}
                receipt["tuning"]["graph_sha256"] = policy["artifact"]["graph_sha256"]
                tuning = receipt["tuning"]
                if receipt.get("physical_plan_sha256", tuning["graph_sha256"]) != tuning["graph_sha256"]:
                    raise ValueError("measured graph differs from the packaged physical plan")
                tuning["ranking"] = policy.get("ranking", "custom" if options.get("selector") else "balanced")
                tuning["screened"] = policy["screened"]
                tuning["holdout"] = policy["scores"]["holdout"][policy["selected"]]
                if "check_prompts" in options:
                    expected = prefix.graph_digest(list(map(prefix.graph_digest, options["check_prompts"])))
                    if policy.get("check_cases_sha256") != expected:
                        raise ValueError("selection did not check the requested panel")
                    tuning["check_cases_sha256"] = expected
                if "protected_graph_sha256" in policy:
                    receipt["tuning"]["protected_graph_sha256"] = policy["protected_graph_sha256"]
                (pair/"sources.json").write_text(json.dumps(receipt, indent=2)+"\n")
            bundle(host, pair, receipt["host_sha256"])
            if save_trials is not None:
                # Keep the exact measurement bytes for independent policy replay.
                save_trials.mkdir(parents=True)
                try:
                    for report in evidence.glob("*.json"):
                        shutil.copyfile(report, save_trials/report.name)
                    shutil.copyfile(pair/"sources.json", save_trials/"sources.json")
                except BaseException:
                    shutil.rmtree(save_trials)
                    raise
        if keep_exports:
            exports.rename(pair/"exports")
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        pair.rename(output)


def measured(host, sources, first, panels, budget, *, direct_stream=None, providers=(), searches=(),
             selector=None, greedy=True, include_default_plans=False, **plan_options):
    from . import compete_plans, competition, strategies

    custom = [p for p in providers if p is not strategies.incumbent]
    providers = []
    if include_default_plans or not (custom or searches):
        replay = (direct_stream and direct_stream["turns"] > 1
                  and plan_options.get("linear_provider") in (None, "cublas-prefill-packed", "cublas-prefill-shared")
                  and not plan_options.get("collector"))
        if plan_options.get("fuse", True):
            proposer = compete_plans.cross_node
            if replay:
                proposer = partial(proposer, allow_replay=True)
            if plan_options.get("prefill_rows") == "auto" and panels == "auto":
                proposer = partial(proposer, timed_prompt="auto")
            providers.append(strategies.variants(proposer, "contiguous",
                                                 compete_plans.contiguous_history))
        if replay:
            providers.append(strategies.pipeline("seed_graph", compete_plans.seed_graph))
        providers.append(strategies.pipeline("contiguous", compete_plans.contiguous_history))
    providers.extend(custom)
    if plan_options.pop("independent_branches", False):
        providers = [strategies.expand(providers, compete_plans.independent_branches)]
    if mode := plan_options.pop("linear_provider", None):
        options = {}
        for key in ("linear_min_rows", "prefill_weight_mib"):
            if key in plan_options:
                options[key] = plan_options.pop(key)
        backends = partial(compete_plans.linear_backends, mode=mode, **options)
        providers = [strategies.expand(providers, backends)]
    compete_plans.compete(host, sources, first, panels, competition.measure_installed, budget, 7,
                          providers=providers, searches=searches, selector=selector, min_speedup=1.0,
                          direct_stream=direct_stream, **plan_options)


def validate_widths(widths, sessions, budget):
    if not sessions or not budget or budget < 1:
        raise ValueError("width measurement requires --max-sessions and --max-session-mib")
    if not widths or len(set(widths)) != len(widths) or min(widths) < 2:
        raise ValueError("provide distinct widths above one")
    for width in widths:
        prefix.session_count(width, sessions)


def calibrate(host, source, first, plan, widths, sessions, budget, workloads=None):
    """Time the primary import, then let paired publication verify identical deployment bytes."""
    from . import compete_plans, select_batch

    command = [host.resolve(strict=True), "import", "--graph"]
    folders = {1: first}
    pool = {}
    compete_plans.share_verified_weights(pool, first, plan["weights_sha256"])
    with TemporaryDirectory(dir=first.parent) as tmp:
        trials = Path(tmp)/"widths"
        subprocess.run([*command, source, trials, "--plan", first/"prefix-plan.json",
                        "--max-sessions", str(sessions), "--stage-widths", *map(str, widths)], check=True)
        weight_hash = WeightDigests()
        for index, width in enumerate(widths):
            folder = trials/str(index)
            prefix.verify_import(folder, plan, width, budget, max_sessions=sessions, weight_hash=weight_hash)
            folders[width] = folder
        compete_plans.share_group(pool, [(folders[w], plan["weights_sha256"]) for w in widths])
        extra = []
        if workloads is not None:
            path = Path(tmp)/"workloads.json"
            path.write_text(json.dumps(workloads, allow_nan=False))
            extra = ["--width-workloads", path]
        report = json.loads(subprocess.check_output([*command, "--measure-widths", *folders.values(), *extra,
                                                     "--fixed-sessions", str(sessions)]))
        if (report.get("task") != "forward" or report.get("max_sessions") != sessions
                or report.get("widths") != list(folders)):
            raise ValueError("unexpected decoder measurement")
        if workloads is not None and report.get("workloads_sha256") != prefix.graph_digest(workloads):
            raise ValueError("measurement did not use the requested width workloads")
        policy = select_batch.screen(report, budget)
        path = first/"width-policy.json"
        path.write_text(json.dumps(policy, indent=2, allow_nan=False)+"\n")
        selected = subprocess.check_output([*command, "--select", path, *folders.values(),
                                            "--max-session-mib", str(budget)], text=True)
        width = policy["batch_size"]
        winner = folders[width]
        if Path(selected.strip()) != winner/"deploy.json":
            raise ValueError("deployment selection mismatch")
        if width != 1:
            for name in ("package", "deploy.json", "mapping.json"):
                (first/name).rename(Path(tmp)/name)
                (winner/name).rename(first/name)
        (first/"width-report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        return width


def build(host, source, peer, output, *, planner, single=False, batch_size=1, max_sessions=None,
          max_session_mib=None, measure_plans=None, measure_widths=None, width_workloads=None, restore=None, **options):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if peer is None:
        if not single or source.suffix not in (".onnx", ".pt2") or not source.is_file():
            raise ValueError("expected one .onnx or .pt2 file for single deployment")
    elif ({source.suffix, peer.suffix} != {".onnx", ".pt2"} or not source.is_file()
            or not peer.is_file() or source.samefile(peer)):
        raise ValueError("expected independent .onnx and .pt2 files")
    if width_workloads is not None:
        if not measure_widths:
            raise ValueError("width workloads require width measurement")
        from .select_batch import validate_workloads
        validate_workloads(width_workloads)
    if measure_widths is not None:
        validate_widths(measure_widths, max_sessions, max_session_mib)
        if batch_size != 1 or measure_plans is not None or options.get("direct_stream"):
            raise ValueError("width measurement requires a serial baseline without direct stream")
    tools = dict(host_sha256=sha(host), planner_sha256=sha(planner))
    sources = {path.suffix[1:]: path for path in (source, peer) if path is not None}
    digests = {key: sha(path) for key, path in sources.items()}
    if len(set(digests.values())) != len(sources):
        raise ValueError("identical source files")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)/"pair"
        first = root/source.suffix[1:]
        second = root/peer.suffix[1:] if peer is not None else None
        if restore is not None:
            if single or measure_plans is not None or measure_widths is not None or batch_size != 1:
                raise ValueError("restore requires independent unmodified decoder imports")
            restore.stage(host, source, first, digests)
        elif measure_plans is not None:
            if batch_size != 1 or max_sessions not in (None, 1) or not max_session_mib:
                raise ValueError("measured plans require a single session and --max-session-mib")
            measured(host, list(sources.values()), first, measure_plans, max_session_mib,
                     paired_output=second, **options)
        else:
            base = source
            if measure_widths:
                base = Path(tmp)/"base"
                prefix.prepare_base(host.resolve(strict=True), source, base)
            prefix.build_deployment(host, base, first, batch_size=batch_size, max_sessions=max_sessions,
                                    max_session_mib=max_session_mib, **options)
        saved = (first/"prefix-plan.json").read_bytes()
        plan = json.loads(saved)
        if plan.get("generation") != "greedy":
            raise ValueError("expected a greedy decoder plan")
        if measure_widths:
            batch_size = calibrate(host, base, first, plan, measure_widths, max_sessions, max_session_mib, width_workloads)
        common = dict(**tools, planned_from=source.suffix[1:], sources=digests)
        if peer is None:
            # Reinspect the source (including external tensors) after planning.
            # This checks consistency, never independent frontend agreement.
            checked = _check_source(host, source, plan, root/"source.json")
        elif single and measure_plans is None and measure_widths is None:
            checked = _check_source(host, peer, plan, root/"peer.json")
        else:
            if measure_plans is None:
                subprocess.run([host.resolve(strict=True), "import", "--graph", peer, second,
                                "--plan", first/"prefix-plan.json", "--batch-size", str(batch_size),
                                *prefix.session_args(max_sessions)], check=True)
                prefix.bind_stream(second, options.get("direct_stream"))
            files, mappings = _verify_pair(first, second, plan, saved, batch_size, max_sessions, max_session_mib)
            if single:
                # verify_import compared the second graph without its prefix
                # and the original weight bytes against both plan digests.
                checked = _source_identity(peer, plan)
        if single:
            if measure_widths:
                # After comparing independent imports, pin the measured scheduler
                # on the published deployment before recording its final digest.
                policy = json.loads((first/"width-policy.json").read_bytes())
                path = first/"deploy.json"
                deployment = json.loads(path.read_bytes())
                deployment["scheduler"] = policy["scheduler"]
                path.write_text(json.dumps(deployment, sort_keys=True, separators=(",", ":"))+"\n")
            files = {name: sha(first/name) for name in
                     ("deploy.json", "prefix-plan.json", "package/worker", "package/muxrt_model.json", "mapping.json")}
            if measure_widths:
                for name in ("width-policy.json", "width-report.json"):
                    files[name] = sha(first/name)
            files["package/weights.bin"] = plan["weights_sha256"]
            schema = "decoder-source-only-v1" if peer is None else "decoder-sources-v1"
            receipt = dict(**common, schema=schema, checked=checked, files=files)
            mapping = json.loads((first/"mapping.json").read_bytes())
            if "physical_plan_sha256" in mapping:
                from .select_batch import digest
                receipt["physical_plan_sha256"] = digest(mapping["physical_plan_sha256"])
            folder, filename = first, "sources.json"
        else:
            if restore is not None:
                restore.check(files, mappings)
            receipt = dict(**common, schema="decoder-pair-v1", mappings=mappings, files=files)
            folder, filename = root, "pair.json"
        if any(sha(path) != digests[key] for key, path in sources.items()):
            raise ValueError("source changed during paired import")
        if tools != dict(host_sha256=sha(host), planner_sha256=sha(planner)):
            raise ValueError("tools changed during paired import")
        (folder/filename).write_text(json.dumps(receipt, sort_keys=True, indent=2)+"\n")
        folder.rename(output)


def _verify_pair(first, second, plan, saved, batch_size, max_sessions, max_session_mib):
    if (first/"package/weights.bin").samefile(second/"package/weights.bin"):
        raise ValueError("expected independent decoder weights")
    prefix.verify_import(second, plan, batch_size, max_session_mib, max_sessions=max_sessions)
    if (first/"prefix-plan.json").read_bytes() != saved:
        raise ValueError("prefix plan changed during peer import")
    (second/"prefix-plan.json").write_bytes(saved)
    files = {}
    for name in ("deploy.json", "prefix-plan.json", "package/worker", "package/muxrt_model.json"):
        files[name] = sha(first/name)
        if files[name] != sha(second/name):
            raise ValueError(f"frontend deployment mismatch: {name}")
    # Both import verifiers independently hashed the staged weight files.
    files["package/weights.bin"] = plan["weights_sha256"]
    mappings = {key: sha(first.parent/key/"mapping.json") for key in ("onnx", "pt2")}
    if len(set(mappings.values())) != 2:
        raise ValueError("expected distinct frontend mappings")
    return files, mappings


def _source_identity(peer, plan):
    return dict(schema="graph-source-v1", format=peer.suffix[1:],
                graph_sha256=plan["graph_sha256"], weights_sha256=plan["weights_sha256"])


def _check_source(host, peer, plan, path):
    """Check the independently normalized peer without staging a second weight file."""
    subprocess.run([host.resolve(strict=True), "import", "--graph", peer, path, "--inspect-source"], check=True)
    report = json.loads(path.read_bytes())
    if report != _source_identity(peer, plan):
        raise ValueError("peer graph or weights differ from selected plan")
    return report


def verify_receipt(report):
    """Check the native replay's prebuilt pair against both import records."""
    from .select_batch import digest

    receipt = report.get("paired_import")
    if not isinstance(receipt, dict) or receipt.get("schema") != "decoder-pair-v1":
        raise ValueError("missing decoder pair receipt")
    imports = report["imports"]
    sources = {key: digest(row["source_sha256"]) for key, row in imports.items()}
    mappings = {key: digest(row["mapping_sha256"]) for key, row in imports.items()}
    if (receipt["planned_from"] not in imports or receipt["sources"] != sources or
            receipt["mappings"] != mappings or len(set(sources.values())) != 2 or
            len(set(mappings.values())) != 2 or receipt["planner_sha256"] != report["planner_sha256"]
            or receipt["host_sha256"] != digest(report.get("import_host_sha256", report["host_sha256"]))):
        raise ValueError("inconsistent decoder pair sources or tools")
    for row in imports.values():
        if receipt["files"] != {"package/worker": row["worker_sha256"],
                                "package/weights.bin": row["weights_sha256"],
                                "package/muxrt_model.json": row["manifest_sha256"],
                                "deploy.json": digest(row["deploy_sha256"]),
                                "prefix-plan.json": row["plan_sha256"]}:
            raise ValueError("inconsistent decoder pair files")
