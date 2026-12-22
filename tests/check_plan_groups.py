"""Compare installed grouped and individual inspection, then publish through adaptive search."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter_ns

from axonmill.compilers.prefix import graph_command
from axonmill.compilers import prefix


WIDTHS = (32, 16, 8, 4)


def candidates(request):
    for width in WIDTHS:
        yield str(width), dict(request.plan, prefill_rows=width)


def follow_up(request, rows):
    if len(rows) == len(WIDTHS):
        if [row.name for row in rows] != list(map(str, WIDTHS)) or not all(row.workspace_bytes for row in rows):
            raise ValueError("incomplete static observations")
        return "2", dict(request.plan, prefill_rows=2)


def check(host, base, work, reverse):
    seed = prefix.compile_plan(base, greedy=True)
    if seed.get("prefill_rows", 0) < max(WIDTHS):
        raise ValueError("expected a stable decoder with at least 32 positions")
    plans = [dict(seed, prefill_rows=n) for n in WIDTHS]
    # Exercise transitions into and out of sampling on the same mapping.
    plans.insert(2, prefix.compile_plan(base))
    wall_ms = dict(single=[], grouped=[])
    reference = None
    order = (True, False) if reverse else (False, True)
    for grouped in (*order, *reversed(order)):
        start = perf_counter_ns()
        batches = [plans] if grouped else [[p] for p in plans]
        reports = [row for batch in batches for row in prefix.inspect_candidates(host, base, batch, work)]
        wall_ms["grouped" if grouped else "single"].append((perf_counter_ns()-start)/1e6)
        for row, plan in zip(reports, plans, strict=True):
            prefix.inspected_cost(row, plan, 1)
        if reference is not None and reports != reference:
            raise ValueError("different manifests or workspace reports")
        reference = reports

    # A single batch policy must apply to every variant.
    paired = plans[:2]
    pair_reports = prefix.inspect_candidates(host, base, paired, work, batch_size=2)
    for row, plan in zip(pair_reports, paired, strict=True):
        prefix.inspected_cost(row, plan, 2)

    bad = work/"bad.json"
    result = work/"result.json"
    bad.write_text(json.dumps([seed, dict(seed, prefill_rows=0), seed]))
    failed = subprocess.run([*graph_command(host), base, result, "--plan", bad, "--inspect-plans"],
                            capture_output=True, text=True, timeout=120)
    if not failed.returncode or "graph inspection failed" not in failed.stderr or result.exists():
        raise ValueError("invalid middle plan must fail native inspection atomically")

    out = work/"selected"
    prefix.build_deployment(host, base, out, greedy=True, providers=[candidates],
                            searches=[follow_up], pack_scratch=True)
    choice = json.loads((out/"plan-choice.json").read_bytes())
    if list(choice["workspace_bytes"]) != [*map(str, WIDTHS), "2"]:
        raise ValueError("incomplete choice receipt")

    def execute(folder):
        job = dict(id="check", model="graph", task="forward", input=dict(token_ids=[1, 8, 15], max_new_tokens=4))
        env = dict(os.environ, PATH=str(host.parent), MUXRT_CACHE=str(work/"cache"))
        data = subprocess.check_output([host, "run", folder/"deploy.json"], input=json.dumps(job)+"\n",
                                       env=env, text=True, timeout=120)
        return json.loads(data)["ok"]["token_ids"]

    control = work/"control"
    prefix.build_deployment(host, base, control, greedy=True)
    tokens = execute(out)
    if len(tokens) != 4 or tokens != execute(control):
        raise ValueError("selected plan differs from default generation")
    def digest(path):
        with path.open("rb") as source:
            return hashlib.file_digest(source, "sha256").hexdigest()

    return dict(wall_ms=wall_ms, reports_sha256=prefix.graph_digest(reports),
                pair_sha256=prefix.graph_digest(pair_reports), host_sha256=digest(host),
                worker_sha256=digest(out/"package/worker"), choice=choice, token_ids=tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "onnx", "pt2"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    rows = {}
    for key in ("onnx", "pt2"):
        with tempfile.TemporaryDirectory() as tmp:
            rows[key] = check(args.host.resolve(), getattr(args, key).resolve(), Path(tmp), key == "pt2")
    for field in ("choice", "token_ids", "host_sha256", "worker_sha256"):
        if rows["onnx"][field] != rows["pt2"][field]:
            raise ValueError("different frontend decisions or outputs")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
