"""Find shared decoder regressions across independent dual-reference captures."""
import argparse
import json
from pathlib import Path

from .choice_quality import reference_engine
from .qualify_decoder import qualify_both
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
    parser.add_argument("--workload", nargs=3, action="append", required=True,
                        metavar=("NAME", "LABELS", "DIRECTORY"))


def run(args):
    def load(name, labels, directory):
        files = [Path(labels)] + [Path(directory)/f"{engine}-{kind}.json.gz"
                                  for engine in ("vllm", "sglang") for kind in ("answers", "perf")]
        return (name, *(json.loads(read_report(p)) for p in files))

    report = evaluate(load(*row) for row in args.workload)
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
