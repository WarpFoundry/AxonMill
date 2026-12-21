"""Find shared decoder regressions across independent dual-reference captures."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .choice_quality import reference_engine
from .qualify_decoder import qualify_both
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
        runs[name] = dict(checkpoint_sha256=checkpoint, graph_sha256=graph,
                          panel_sha256=labels["prefix"], **result)
    if len(runs) < 2:
        raise ValueError("expected at least two workloads")
    shared = {}
    for engine in ("vllm", "sglang"):
        failures = [set(r["references"][engine]["failures"]) for r in runs.values()]
        shared[engine] = sorted(set.intersection(*failures))
    return dict(setup=common[0], shared_failures=shared, workloads=runs,
                passed=all(r["passed"] for r in runs.values()))


def arguments(parser):
    parser.add_argument("--require-selection", action="store_true",
                        help="replay each plan selection and bind it to the external measurements")
    parser.add_argument("--workload", nargs=3, action="append", required=True,
                        metavar=("NAME", "LABELS", "DIRECTORY"))


def load_workload(labels, directory, require_selection):
    raw = Path(labels).read_bytes()
    try:
        questions = json.loads(gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw)
    except EOFError as exc:
        raise ValueError("truncated workload labels") from exc
    root = Path(directory)
    captures = [json.loads(read_report(root/f"{engine}-{kind}.json.gz"))
                for engine in ("vllm", "sglang") for kind in ("answers", "perf")]
    # qualify_both also requires the same native deployment across engines.
    selection = (promotion.verify_selection(root, *captures[:2], hashlib.sha256(raw).hexdigest())
                 if require_selection else None)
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
    for name, labels, directory, *source in args.workload:
        if runtime:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
                raise ValueError("unsafe bundle name")
            sources[name] = Path(source[0])
        records, selection = load_workload(labels, directory, args.require_selection or bool(runtime))
        captures.append((name, *records))
        if selection is not None:
            selections[name] = selection
    report = evaluate(captures)
    if args.require_selection or runtime:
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
