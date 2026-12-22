"""Find shared decoder regressions across independent dual-reference captures."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
from statistics import median
from tempfile import TemporaryDirectory

from .choice_quality import reference_engine
from .qualify_decoder import LENGTHS, divergence, qualify_both
from . import promotion
from .select_regions import read_report


def evaluate(captures):
    runs = {}
    common = None
    checkpoints, graphs = set(), set()
    for name, labels, q, p, q2, p2 in captures:
        if not name or name in runs:
            raise ValueError("expected unique workload names")
        result = qualify_both(labels, q, p, q2, p2)
        identity = p["identity"]
        checkpoint, graph = identity["checkpoint_sha256"], identity["graph_sha256"]
        if checkpoint in checkpoints or graph in graphs:
            raise ValueError("expected different checkpoints and graphs")
        checkpoints.add(checkpoint)
        graphs.add(graph)
        setup = {k: p[k] for k in ("hardware", "device_sha256", "host_sha256", "sdk_sha256", "capacity")}
        setup.update(worker_sha256=identity["worker_sha256"], direct_stream=identity.get("direct_stream"),
                     versions={reference_engine(a): a["reference"]["version"] for a in (q, q2)})
        # Tokenizers and token IDs can differ. Keep every original question and answer.
        binding = (setup, labels["data"], labels["rows"])
        if common is not None and common != binding:
            raise ValueError("different engine, hardware, questions or reference versions")
        common = binding
        drift = dict(plan_sha256=identity.get("plan_sha256"), seed=p["seed"],
                     prompts_sha256=p["prompts_sha256"],
                     references={reference_engine(quality): divergence(labels, quality, timings)
                                 for quality, timings in ((q, p), (q2, p2))})
        runs[name] = dict(divergence=drift, checkpoint_sha256=checkpoint, graph_sha256=graph,
                          panel_sha256=labels["prefix"], **result)
    if len(runs) < 2:
        raise ValueError("expected at least two workloads")
    shared = {}
    for engine in ("vllm", "sglang"):
        failures = [set(r["references"][engine]["failures"]) for r in runs.values()]
        shared[engine] = sorted(set.intersection(*failures))
    return dict(setup=common[0], shared_failures=shared, workloads=runs,
                passed=all(r["passed"] for r in runs.values()))


def plan_coverage(policy, reports, references):
    """Estimate where switching plans could help, without changing qualification."""
    winner = policy["selected"]
    names = sorted(policy["scores"]["screen"])
    eligible = [name for name in names
                if all(not panel[name]["failures"] for panel in policy["scores"].values())
                and reports[0]["artifacts"][name]["session_mib"] <= policy["max_session_mib"]]
    if winner not in eligible:
        raise ValueError("selected decoder is not eligible")
    # Each replay has already been checked for identical launches and cases.
    # Pair medians inside the same import, panel and launch order.
    groups = []
    for report in reports:
        if report["generated"] != 16 or report["prompt_lengths"] != list(LENGTHS):
            raise ValueError("plan coverage requires matched 16-token trials at all release lengths")
        for start in range(0, len(report["runs"]), len(names)):
            groups.append({r["name"]: r for r in report["runs"][start:start+len(names)]})
    cells = {}
    joint = set(eligible)
    for phase, field in (("first", "first_ns"), ("decode", "next15_ns")):
        for i, length in enumerate(LENGTHS):
            targets = []
            for peer in references.values():
                measured = peer["by_prompt_tokens"][str(length)]
                targets.extend(1/item[phase+"_speedup"] for item in [measured, *measured["by_order"].values()])
            required = max(targets)
            ratios = {name: [median(g[winner][field][i])/median(g[name][field][i]) for g in groups]
                      for name in names}
            floor = {name: min(ratios[name]) for name in eligible}
            best = max(eligible, key=floor.get)
            joint.intersection_update(name for name in eligible if floor[name] >= required)
            cells[f"{phase}@{length}"] = dict(required=required, best_consistent=best,
                consistent_gain=floor[best], fastest_observed_gain=max(map(max, ratios.values())))
    return dict(plans=len(names), eligible=len(eligible), selected=winner,
                cells=cells, consistent_candidates=sorted(joint))


def arguments(parser):
    parser.add_argument("--plan-coverage", action="store_true",
                        help="estimate phase gaps across measured plans, implies --require-selection")
    parser.add_argument("--require-selection", action="store_true",
                        help="replay each plan selection and bind it to the external measurements")
    parser.add_argument("--workload", nargs=3, action="append", required=True,
                        metavar=("NAME", "LABELS", "DIRECTORY"))


def load_workload(labels, directory, require_selection, *, coverage=False):
    raw = Path(labels).read_bytes()
    try:
        questions = json.loads(gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw)
    except EOFError as exc:
        raise ValueError("truncated workload labels") from exc
    root = Path(directory)
    captures = [json.loads(read_report(root/f"{engine}-{kind}.json.gz"))
                for engine in ("vllm", "sglang") for kind in ("answers", "perf")]
    # qualify_both also requires the same native deployment across engines.
    selection = (promotion.verify_selection(root, *captures[:2], hashlib.sha256(raw).hexdigest(),
                                            include_trials=coverage)
                 if require_selection or coverage else None)
    return (questions, *captures), selection


def register_promotion(commands):
    cmd = commands.add_parser("promote-decoder-suite-v1", allow_abbrev=False,
                              help="publish native bundles together after all measured pairs qualify")
    cmd.add_argument("--workload", nargs=4, action="append", required=True,
                     metavar=("NAME", "LABELS", "REPORTS", "DEPLOYMENT"))
    cmd.add_argument("--bundle-runtime", type=Path, required=True)
    cmd.add_argument("--output", type=Path, required=True)
    cmd.set_defaults(run=run, require_selection=True)


def publish_suite(captures, sources, host, destination):
    """Stage all verified runtimes on the destination filesystem before one rename."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    digests = {}
    with TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp)/"bundles"
        for name, labels, quality, perf, q2, p2 in captures:
            decision = promotion.select(labels, [("measured", quality, perf, q2, p2)])
            policy = promotion.deployment_policy(perf, decision)
            digests[name] = promotion.publish(sources[name], root/name, policy, runtime=host)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        root.rename(destination)
    return digests


def run(args):
    captures, selections, sources = [], {}, {}
    runtime = getattr(args, "bundle_runtime", None)
    coverage = getattr(args, "plan_coverage", False)
    for name, labels, directory, *source in args.workload:
        if runtime:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
                raise ValueError("unsafe bundle name")
            sources[name] = Path(source[0])
        records, selection = load_workload(labels, directory, args.require_selection or bool(runtime), coverage=coverage)
        captures.append((name, *records))
        if selection is not None:
            selections[name] = selection
    report = evaluate(captures)
    if coverage:
        report["plan_coverage"] = {
            name: plan_coverage(*selection.pop("trials"), report["workloads"][name]["references"])
            for name, selection in selections.items()}
    if args.require_selection or runtime or coverage:
        report["selections"] = selections
    if runtime and report["passed"]:
        report["policy_sha256"] = publish_suite(captures, sources, runtime, args.output)
    print(json.dumps(report, indent=2, allow_nan=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    try:
        run(parser.parse_args())
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        parser.error(str(exc))
