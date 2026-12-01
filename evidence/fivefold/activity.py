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
    for line in path.read_text().splitlines():
        start, end, name = line.split("\t")
        start, end = int(start), int(end)
        if end < start:
            raise ValueError("negative CUPTI interval")
        times[name] += end - start
        rows.append((start, end))
    rows.sort()
    end = rows[0][0]
    active = 0
    for begin, stop in rows:
        active += max(0, stop - max(end, begin))
        end = max(end, stop)
    span = end - rows[0][0]
    return dict(
        events=len(rows),
        span_ms=span / 1e6,
        active_ms=active / 1e6,
        gap_ms=(span - active) / 1e6,
        top_kernel_ms={k: v / 1e6 for k, v in times.most_common(8)},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "candidate", "panel_root", "activity_lib", "output"):
        parser.add_argument(key, type=Path)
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
