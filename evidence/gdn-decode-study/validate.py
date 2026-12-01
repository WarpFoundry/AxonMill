"""Replay frozen requests through separately packaged eager and graph MuxRT workers."""

import argparse
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

from axonmill.measure import endpoints, exchange
from axonmill.package import emit

parser = argparse.ArgumentParser()
for arg in ("source", "panels", "output"):
    parser.add_argument(arg, type=Path)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
packages = []
for name, recipe in (("base", []), ("graph", [{"plugin": "gdn_graph", "batches": [1, 4]}])):
    package = args.output / name
    emit(args.source, package, name, recipe, context=8192, max_batch=4, attention="auto")
    shutil.copyfile(Path(__file__).with_name("cached_worker.py"), package / "cached_worker.py")
    manifest = package / "muxrt_model.json"
    spec = json.loads(manifest.read_text())
    spec["entrypoint"] = "cached_worker:build"
    spec["files"].append("cached_worker.py")
    manifest.write_text(json.dumps(spec))
    packages.append(package)

with TemporaryDirectory(dir=args.output) as transfer, endpoints(
    os.environ["MUXRT_BIN"], packages, os.environ["WORKER_PYTHON"],
    args.output / "cache", args.output, 1000, native=True,
    worker_env={"AXON_STUDY_TRANSFER": transfer},
) as socket:
    scores = args.output / "quality.jsonl"
    for bank in ("flat", "agent"):
        for line in (args.panels / f"search-{bank}.jsonl").read_text().splitlines():
            row = json.loads(line)
            start, end = row["target_token_span"]
            start = max(start, 2)
            end = min(end, start + 8)
            assert start < end, row["id"]
            data = dict(input_ids=row["input_ids"][:end], target_token_span=[start, end])
            for name in ("base", "graph"):
                result = exchange(socket, dict(
                    model=name, id=uuid4().hex, task="rsi-score", input=dict(**data, side=name)
                ))["ok"]
            with scores.open("a") as stream:
                stream.write(json.dumps(dict(id=row["id"], bank=bank, **result)) + "\n")

    speeds = args.output / "speed.jsonl"
    for panel in ("short", "long"):
        rows = [json.loads(line)["input_ids"] for line in
                (args.panels.parent / "panels" / f"search-{panel}.jsonl").read_text().splitlines()]
        for batch in (1, 4):
            for repeat in range(7):
                inputs = [rows[(i + repeat) % len(rows)] for i in range(batch)]
                pair = {}
                for name in (("base", "graph") if repeat % 2 == 0 else ("graph", "base")):
                    pair[name] = exchange(socket, dict(
                        id=uuid4().hex, model=name, task="rsi-generate",
                        input=dict(input_ids=inputs, output_tokens=17),
                    ))["ok"]
                record = dict(panel=panel, batch=batch, repeat=repeat,
                              equal_tokens=pair["base"]["token_ids"] == pair["graph"]["token_ids"],
                              times={n: {k: v[k] for k in ("prefill_s", "decode_s")} for n, v in pair.items()})
                with speeds.open("a") as stream:
                    stream.write(json.dumps(record) + "\n")
