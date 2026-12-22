"""Bind trusted opaque calls without installing source kernels or rewriting the graph."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from .prefix import graph_command
from .native_regions import check_libraries, iteration_coverage, replay, row_coverage, sha
from .strategies import load


def offer(source, library, providers, extra=()):
    calls = []
    for provider in providers:
        calls.extend(provider(source.suffix))
    if not calls:
        raise ValueError("no native bindings for this frontend")
    plan = dict(schema="matrix-bindings-v1", source_sha256=sha(source),
                library_sha256=sha(library), calls=calls)
    if extra:
        plan.update(schema="matrix-bindings-v2", extra_library_sha256=[sha(path) for path in extra])
    return plan


def build(host, source, output, library, providers, examples, expected, *, rows=None, iterations=None, extra=()):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if not isinstance(examples, list) or not examples or not isinstance(expected, list) or len(expected) != len(examples):
        raise ValueError("expected one reference output per input")
    plan = offer(source, library, providers, extra)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp)/"candidate"
        path = Path(tmp)/"bindings.json"
        path.write_text(json.dumps(plan, allow_nan=False))
        cmd = [*graph_command(host), source, staged, "--bindings", path, "--operator-library", library]
        for other in extra:
            cmd.extend(["--extra-library", other])
        if rows is not None:
            cmd.extend(["--row-range", *map(str, rows)])
        if iterations is not None:
            cmd.extend(["--max-iterations", str(iterations)])
        subprocess.run(cmd, check=True, timeout=180, stdout=subprocess.DEVNULL)
        package = staged/"package"
        receipt = json.loads((staged/"mapping.json").read_bytes())
        check_libraries(package, plan)
        if receipt.get("native_plan") != dict(plan, weights_sha256=sha(package/"weights.bin")):
            raise ValueError("unconfirmed direct bindings")
        target = json.loads((package/"muxrt_model.json").read_bytes())["targets"]["cuda"]
        graph = target["worker_options"]["graph"]
        if (graph.get("row_range") != (list(rows) if rows is not None else None)
                or graph.get("max_iterations") != iterations
                or not any(node["op"] == "native" for node in graph["nodes"])):
            raise ValueError("missing native calls or changed bounds")
        coverage = row_coverage(graph, examples)
        counts = iteration_coverage(graph, examples)
        if json.loads(replay(host, staged, examples)) != expected:
            raise ValueError("direct native outputs differ from references")
        staged.rename(output)
    return dict(bindings=plan, rows=coverage, iterations=counts, exact=len(expected))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "source", "output", "library", "examples", "expected"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--provider", required=True, action="append")
    parser.add_argument("--extra-library", type=Path, action="append", default=[])
    parser.add_argument("--row-range", type=int, nargs=2)
    parser.add_argument("--max-iterations", type=int)
    args = parser.parse_args()
    result = build(args.host, args.source, args.output, args.library,
                   [load(name) for name in args.provider], json.loads(args.examples.read_bytes()),
                   json.loads(args.expected.read_bytes()), rows=args.row_range, iterations=args.max_iterations,
                   extra=args.extra_library)
    print(json.dumps(result, indent=2))
