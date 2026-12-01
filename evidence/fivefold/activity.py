"""Collect warm prefill and decode device intervals for two sealed MuxRT packages."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import uuid

from axonmill.measure import endpoints, exchange
from axonmill.package import package_hashes
from axonmill.source import digest, link


def summarize(path):
    times = Counter()
    rows = []
    fp8_intervals = []
    other_intervals = []
    fp4_intervals = []
    outside_fp4 = []
    for line in path.read_text().splitlines():
        start, end, name = line.split("\t")
        start, end = int(start), int(end)
        if end < start:
            raise ValueError("negative CUPTI interval")
        times[name] += end - start
        interval = start, end
        rows.append(interval)
        fp8_gemm = (name.startswith("sm89_xmma_gemm_e4m3") or
                    (name.startswith("cutlass3x_sm120_bstensorop_") and "ue8m0xe4m3" in name) or
                    ("dense_blockscaled_gemm_sm120" in name and "Valuetypef8E4M3" in name))
        (fp8_intervals if fp8_gemm else other_intervals).append(interval)
        fp4_gemm = "dense_blockscaled_gemm_sm120" in name and "f4E2M1" in name
        (fp4_intervals if fp4_gemm else outside_fp4).append(interval)

    def union_duration(intervals):
        active = end = 0
        for begin, stop in sorted(intervals):
            active += max(0, stop - max(end, begin))
            end = max(end, stop)
        return active

    active = union_duration(rows)
    fp8_only = active - union_duration(other_intervals)
    span = max(e for _, e in rows) - min(b for b, _ in rows)
    return dict(
        events=len(rows),
        span_ms=span / 1e6,
        active_ms=active / 1e6,
        gap_ms=(span - active) / 1e6,
        fp4_gemm_events=len(fp4_intervals),
        fp4_gemm_exclusive_ms=(active - union_duration(outside_fp4)) / 1e6,
        fp8_gemm_events=len(fp8_intervals),
        fp8_gemm_exclusive_ms=fp8_only / 1e6,
        span_if_fp8_halved_ms=(span - fp8_only / 2) / 1e6,
        top_kernel_ms={k: v / 1e6 for k, v in times.most_common(8)},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "candidate", "panel_root", "activity_lib", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--host", action="store_true", help="collect Python call counts and elapsed time instead of CUPTI intervals")
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    packages = []
    inputs = {}
    for role in ("base", "candidate"):
        source = getattr(args, role)
        inputs[role] = package_hashes(source)
        pkg = root / role
        shutil.copytree(source, pkg, copy_function=link)
        shutil.copyfile(
            Path(__file__).with_name("trace_worker.py"), pkg / "trace_worker.py"
        )
        manifest = pkg / "muxrt_model.json"
        spec = json.loads(manifest.read_text())
        spec.update(model=role, entrypoint="trace_worker:build")
        spec["files"].append("trace_worker.py")
        manifest.unlink()
        manifest.write_text(json.dumps(spec))
        packages.append(pkg)
    with endpoints(
        os.environ["MUXRT_BIN"],
        packages,
        os.environ["WORKER_PYTHON"],
        root / "cache",
        root,
        1000,
        native=True,
        worker_env={
            "AXON_ACTIVITY_LIB": str(args.activity_lib.resolve()),
            "AXON_TRACE_DIR": str(root),
            "AXON_HOST_PROFILE": "1" if args.host else "0",
        },
    ) as sock:
        for panel in ("short", "long"):
            src = args.panel_root / "panels" / f"confirm-{panel}.jsonl"
            inputs[panel] = digest(src)
            prompts = [
                json.loads(line)["input_ids"] for line in src.read_text().splitlines()
            ]
            for batch in (1, 4):
                for role in ("base", "candidate"):
                    for trace in (False, True):
                        data = dict(input_ids=prompts[:batch], output_tokens=5)
                        if trace:
                            data["trace_panel"] = panel
                        exchange(
                            sock,
                            dict(
                                id=uuid.uuid4().hex,
                                model=role,
                                task="rsi-generate",
                                input=data,
                            ),
                        )
    if args.host:
        cases = {p.name.removesuffix(".host.json"): json.loads(p.read_text()) for p in sorted(root.glob("*.host.json"))}
        if len(cases) != 16:
            raise ValueError("incomplete Python profile matrix")
        (root / "host-profile.json").write_text(json.dumps(dict(cases=cases, source=inputs), indent=2) + "\n")
        return
    result = {path.stem: summarize(path) for path in sorted(root.glob("*.tsv"))}
    if len(result) != 16:
        raise ValueError("incomplete trace matrix")
    (root / "activity.json").write_text(
        json.dumps(
            dict(
                cases=result,
                source=inputs,
                activity_lib_sha256=digest(args.activity_lib),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
