"""Offline publication of qualified, measured BF16 graph deployments."""
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from .placement import check_placement
from .runtime_bundle import bundle
from .select_regions import decode_first, read_report, replay_policy, stream_profile
from . import external, strategies, text_assets
from .choice_quality import reference_engine
from .qualify_decoder import qualify, qualify_both


@dataclass(frozen=True, kw_only=True)
class Measured(strategies.Candidate):
    first_speedup: float
    decode_speedup: float
    peak_mib: float
    correct: int
    questions: int


def stream_trial(perf):
    """Only a measured, deployable policy may vary independently of the graph."""
    identity = perf["identity"]
    profile = identity.get("direct_stream")
    if profile and "device_sha256" in perf and "plan_sha256" in identity:
        return profile["turns"], profile["cpu_placement"]
    return None


def comparable(quality, perf):
    """Hold the workload and reference fixed, allowing different native plans."""
    identity = perf["identity"]
    runtime = perf["runs"][0]["runtime"]
    if stream_trial(perf):
        # The launcher mask is the input resource grant. The active subset
        # and the turn limit are outcomes of the qualified deployment policy.
        runtime = ("bound", {k: v for k, v in runtime.items()
                             if k not in ("active", "topology", "cpu_placement", "stream_turns")})
    return (perf.get("device_sha256"), tuple(perf[k] for k in ("hardware", "host_sha256", "sdk_sha256", "capacity",
                                     "prompts_sha256", "tokenizer_sha256")),
            tuple(identity[k] for k in ("checkpoint_sha256", "config_sha256", "weights_sha256",
                                         "verified_parameters", "worker_sha256")),
            reference_engine(quality), quality["reference"], quality["answers"][reference_engine(quality)],
            [sample["ids"] for sample in perf["runs"][1]["samples"]],
            runtime)


def select(labels, trials, *, selector=strategies.speed, budget=None, details=False):
    if budget is not None and (type(budget) is not int or budget < 1):
        raise ValueError("expected positive session budget")
    fixed = None
    eligible = []
    results = {}
    seen = set()
    graphs = {}
    profiles = {}
    masks = {}
    for name, quality, perf, *second in trials:
        if not name.strip() or name in results or quality.get("comparison") != "frontends-v1":
            raise ValueError("expected named dual-frontend evidence")
        if second:
            if len(second) != 2 or reference_engine(quality) != "vllm":
                raise ValueError("expected vLLM followed by SGLang")
            checks = qualify_both(labels, quality, perf, *second)["references"]
            key = (comparable(quality, perf), comparable(*second))
        else:
            checks = {reference_engine(quality): qualify(labels, quality, perf)}
            key = comparable(quality, perf)
        checked = checks[reference_engine(quality)]
        if fixed is not None and fixed != key:
            raise ValueError("different workload, device, placement or reference")
        fixed = key
        identity = perf["identity"]
        manifest = identity["manifest_sha256"]
        profile = stream_trial(perf)
        if (manifest, profile) in seen:
            raise ValueError("duplicate measured deployment")
        seen.add((manifest, profile))
        if profile:
            profiles[name] = identity["direct_stream"]
            placement = perf["runs"][0]["runtime"]
            mask = placement["active"], placement.get("topology")
            if masks.setdefault(profile[1], mask) != mask:
                raise ValueError("active CPUs changed for the same placement")
            # Scheduling variants of a single graph must preserve actual
            # predictions, including wrong answers and full decode traces.
            graph = ({k: v for k, v in identity.items() if k != "direct_stream"},
                     quality["sources"], quality["mappings"], quality["answers"],
                     [s["ids"] for s in perf["runs"][0]["samples"]])
            if graphs.setdefault(manifest, graph) != graph:
                raise ValueError("stream policy changed graph, sources or native outputs")
        session = identity["session_mib"]
        if type(session) is not int or session < 1:
            raise ValueError("invalid session reservation")
        panels = [panel for check in checks.values() for panel in check["by_prompt_tokens"].values()]
        floors = {phase: min(group[phase+"_speedup"] for row in panels
                             for group in (row, *row["by_order"].values()))
                  for phase in ("first", "decode")}
        failures = ([f"{engine}/{reason}" for engine, check in checks.items() for reason in check["failures"]]
                    if second else list(checked["failures"]))
        if budget is not None and session > budget:
            failures.append("session_budget")
        results[name] = dict(manifest_sha256=manifest, session_mib=session, failures=failures,
                             worst_speedup=floors, peak_mib=max(r["peak_mib"] for r in panels),
                             correct=checked["quality"]["totals"]["onnx"]["correct"])
        if details:
            results[name]["checks"] = checks
        turns = (perf["runs"][0].get("runtime") or {}).get("stream_turns", 1)
        if turns > 1:
            results[name]["stream_turns"] = turns
        if not failures:
            eligible.append(Measured(name, session, speedup=min(floors.values()),
                                     first_speedup=floors["first"], decode_speedup=floors["decode"],
                                     peak_mib=results[name]["peak_mib"], correct=results[name]["correct"],
                                     questions=checked["quality"]["questions"]))
    if not results:
        raise ValueError("no candidates")
    if len(profiles) > 1:
        for name, profile in profiles.items():
            results[name]["direct_stream"] = profile
    winner = strategies.choose(eligible, selector, budget) if eligible else None
    return dict(schema="decoder-promotion-v2" if len(checks) == 2 else "decoder-promotion-v1",
                references=list(checks), selected=winner, trials=results, max_session_mib=budget)


def deployment_policy(perf, report):
    """Translate externally qualified evidence into the runtime selection contract."""
    identity = perf["identity"]
    if "device_sha256" not in perf or "plan_sha256" not in identity:
        raise ValueError("publication requires a new capture with device and physical plan identities")
    winner = report["selected"]
    if not winner or report["trials"][winner]["failures"]:
        raise ValueError("cannot publish a rejected candidate")
    trial = report["trials"][winner]
    if any(identity[key] != trial[key] for key in ("manifest_sha256", "session_mib")):
        raise ValueError("different measured winner")
    artifact = {key: identity[key] for key in
                ("manifest_sha256", "worker_sha256", "weights_sha256", "session_mib")}
    artifact["graph_sha256"] = identity["plan_sha256"]
    runtime = perf["runs"][0].get("runtime")
    if runtime is not None:
        check_placement(runtime, physical=True)
        artifact["direct_stream"] = stream_profile(runtime.get("stream_turns", 1), runtime["cpu_placement"])
    if "direct_stream" in trial and (trial["direct_stream"] != identity.get("direct_stream")
                                      or trial["direct_stream"] != artifact.get("direct_stream")):
        raise ValueError("different measured stream winner")
    return dict(schema="graph-decoder-v1", selected=winner, artifact=artifact,
                hardware=perf["hardware"], host_sha256=perf["host_sha256"], tokenizer_sha256=perf["tokenizer_sha256"],
                device_sha256=perf["device_sha256"], measured_runtime=perf["runs"][0].get("runtime"),
                max_session_mib=report["max_session_mib"] or identity["session_mib"])


def publish(source, destination, policy, *, runtime=None):
    """Copy only runtime files, checking the staged bytes before publication."""
    identity = policy["artifact"]
    deploy = dict(models=[dict(path="package", device="gpu", prewarm=False)])
    actual = json.loads((source/"deploy.json").read_bytes())
    if "direct_stream" in actual and "direct_stream" in identity:
        deploy["direct_stream"] = identity["direct_stream"]
    if json.dumps(actual, sort_keys=True) != json.dumps(deploy, sort_keys=True):
        raise ValueError("unexpected source deployment")
    if "direct_stream" in identity:
        deploy["direct_stream"] = identity["direct_stream"]
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp)/"release"
        package = root/"package"
        package.mkdir(parents=True)
        for file, key in (("worker", "worker"), ("weights.bin", "weights"), ("muxrt_model.json", "manifest")):
            path = package/file
            shutil.copyfile(source/"package"/file, path)
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != identity[key+"_sha256"]:
                    raise ValueError(f"measured artifact changed: {file}")
        if (source/"text.json").exists():
            profile = json.loads((source/"text.json").read_bytes())
            if (profile.get("schema") != "decoder-text-v1"
                    or profile.pop("manifest_sha256") != identity["manifest_sha256"]
                    or profile.get("tokenizer_sha256") != policy.get("tokenizer_sha256")):
                raise ValueError("text deployment differs from measured decoder")
            text_assets.install(source, root, profile, identity["manifest_sha256"])
        (package/"worker").chmod(0o755)
        manifest = json.loads((package/"muxrt_model.json").read_bytes())
        target = manifest["targets"]["cuda"]
        if (manifest["model"] != "graph" or manifest["tasks"] != ["forward"]
                or set(manifest["targets"]) != {"cuda"}
                or sorted(manifest["files"]) != ["weights.bin", "worker"]
                or target["native_worker"] != "worker" or target["max_sessions"] != 1
                or target["session_mib"]["$device"] != identity["session_mib"]):
            raise ValueError("unexpected deployment contract")
        (root/"deploy.json").write_text(json.dumps(deploy)+"\n")
        data = (json.dumps(policy, indent=2, allow_nan=False)+"\n").encode()
        (root/"policy.json").write_bytes(data)
        if runtime is not None:
            if not (root/"text.json").is_file():
                raise ValueError("runtime bundle requires a deployment built with --text")
            bundle(runtime, root, policy["host_sha256"])
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        root.rename(destination)
        return hashlib.sha256(data).hexdigest()


def verify_selection(directory, quality, perf, labels_digest, *, include_trials=False):
    """Bind two internal measurements to the exact externally measured plan."""
    raw = (directory/"build.json").read_bytes()
    build = json.loads(raw)
    first, repeat = [read_report(directory/f"run-{i}.json.gz") for i in (0, 1)]
    selector = decode_first if build["selection"].get("ranking") == "decode-first" else strategies.speed
    policy = replay_policy(first, [repeat], build["selection"]["max_session_mib"], min_speedup=1.0,
                           selector=selector, protect_graph=build["selection"].get("protected_graph_sha256"))
    if policy != build["selection"] or policy["schema"] != "graph-decoder-v1":
        raise ValueError("cannot reproduce internal decoder choice")
    run = json.loads(first)
    receipt = build["receipt"]
    if (receipt["schema"] != "decoder-pair-v1" or receipt["host_sha256"] != perf["host_sha256"]
            or build["labels_sha256"] != labels_digest or build["panel_sha256"] != quality["panel_sha256"]
            or any(quality[k] != receipt[k] for k in ("sources", "mappings"))
            or any(run[k] != perf[k] for k in ("hardware", "host_sha256", "device_sha256"))
            or any(build[k] != perf[k] for k in ("hardware", "device_sha256"))):
        raise ValueError("different selection and qualification inputs")
    identity = perf["identity"]
    # The internal graph digest covers the physical deployment excluding batch admission.
    artifact = {k: identity[k] for k in ("manifest_sha256", "worker_sha256", "weights_sha256", "session_mib")}
    artifact["graph_sha256"] = identity["plan_sha256"]
    if "direct_stream" in identity:
        artifact["direct_stream"] = identity["direct_stream"]
    files = receipt["files"]
    if (artifact != policy["artifact"] or files["package/muxrt_model.json"] != identity["manifest_sha256"]
            or files["package/worker"] != identity["worker_sha256"]
            or files["package/weights.bin"] != identity["weights_sha256"]):
        raise ValueError("external comparison used another deployment")
    result = dict(selected=policy["selected"], build_sha256=hashlib.sha256(raw).hexdigest())
    if include_trials:
        result["trials"] = (policy, [run, json.loads(repeat)])
    return result


def run(args):
    runtime = getattr(args, "bundle_runtime", None)
    if runtime is not None and not args.output:
        raise ValueError("--bundle-runtime requires --output and --deployment")
    raw_labels = args.labels.read_bytes()
    labels = json.loads(gzip.decompress(raw_labels))
    trials, evidence = [], {}
    for name, *paths in args.candidate:
        raw = [read_report(Path(p)) for p in paths]
        trials.append((name, *map(json.loads, raw)))
        fields = ("answers_sha256", "perf_sha256")
        if len(paths) == 4:
            fields = tuple(f"{engine}_{field}" for engine in ("vllm", "sglang") for field in fields)
        evidence[name] = dict(zip(fields, [hashlib.sha256(b).hexdigest() for b in raw], strict=True))
    selections = getattr(args, "selection", [])
    if selections:
        paths = dict(selections)
        if len(paths) != len(selections) or set(paths) != set(evidence):
            raise ValueError("supply exactly one selection per candidate")
        for name, quality, perf, *_ in trials:
            evidence[name]["selection"] = verify_selection(
                Path(paths[name]), quality, perf, hashlib.sha256(raw_labels).hexdigest())
    folders = dict(args.deployment)
    if (len(folders) != len(args.deployment) or (folders and not args.output)
            or (args.output and set(folders) != set(evidence))):
        raise ValueError("supply --output and exactly one --deployment per candidate together")
    strategy = hashlib.sha256(args.select_with.read_bytes()).hexdigest() if args.select_with else None
    selector = external.selector(args.select_with) if args.select_with else strategies.speed
    report = select(labels, trials, selector=selector, budget=args.max_session_mib, details=args.details)
    if args.select_with and hashlib.sha256(args.select_with.read_bytes()).hexdigest() != strategy:
        raise ValueError("selector changed during evaluation")
    report.update(evidence=evidence, labels_sha256=hashlib.sha256(raw_labels).hexdigest(),
                  selector_sha256=strategy)
    winner = report["selected"]
    if winner and args.output:
        measured = next(perf for name, _, perf, *_ in trials if name == winner)
        policy = deployment_policy(measured, report)
        report["policy_sha256"] = publish(Path(folders[winner]), args.output, policy, runtime=runtime)
    print(json.dumps(report, indent=2, allow_nan=False))
    if winner is None:
        raise SystemExit(1)


def register(commands):
    for version, fields in (("v1", ("NAME", "ANSWERS", "PERF")),
                            ("v2", ("NAME", "VLLM_ANSWERS", "VLLM_PERF", "SGLANG_ANSWERS", "SGLANG_PERF"))):
        cmd = commands.add_parser("promote-decoder-"+version, allow_abbrev=False, help=__doc__)
        cmd.set_defaults(run=run)
        cmd.add_argument("--labels", type=Path, required=True)
        cmd.add_argument("--candidate", action="append", nargs=len(fields), required=True, metavar=fields)
        if version == "v2":
            cmd.add_argument("--bundle-runtime", type=Path, metavar="MUXRT",
                             help="include the measured native host and probe after both references pass")
            cmd.add_argument("--selection", action="append", nargs=2, default=[], metavar=("NAME", "DIRECTORY"),
                             help="recompute internal selection and bind it to each external comparison")
        cmd.add_argument("--max-session-mib", type=int)
        cmd.add_argument("--details", action="store_true",
                         help="include quality, memory and per-order timing checks for each reference")
        cmd.add_argument("--select-with", type=Path)
        cmd.add_argument("--deployment", action="append", nargs=2, default=[], metavar=("NAME", "FOLDER"))
        cmd.add_argument("--output", type=Path)
