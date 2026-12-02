"""Run all RSI throughput fixtures on one dedicated MuxRT GPU worker at a time."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import uuid

from .campaign import bench_package, load
from .controller import save
from .package import package_hashes
from .measure import endpoints
from .telemetry import monitor
from .source import digest


def run(exp, packages, work, batches, output_tokens=65, cases=None):
    settings = exp["settings"]
    root = Path(settings["rsi"])
    grant = settings.get("throughput_grant_mib", 13824)
    sys.path.insert(0, str(root))
    from eval_data import load_rows
    from evaluate import measure_wave, warm_rows, waves

    cfg = load(root / "evaluation.example.json")
    if portable := settings.get("rendered_speed"):
        paths, vocab = portable
        for name in cfg["speed"]["datasets"]:
            cfg["datasets"][name].update(
                path=paths["mixed" if name == "mixed" else "longbench"],
                vocab_sha256=vocab,
            )
    work.mkdir(exist_ok=True, parents=True)
    receipt = work / "inputs.json"
    inputs = dict(
        environment=exp["environment"],
        output_tokens=output_tokens,
        grant_mib=grant,
        batches=batches,
        packages={side: package_hashes(package) for side, package in packages.items()},
        fixtures={
            name: digest(root / cfg["datasets"][name]["path"])
            for name in cfg["speed"]["datasets"]
        },
    )
    if receipt.exists() and load(receipt) != inputs:
        raise ValueError("throughput inputs changed; use a new directory")
    save(receipt, inputs)
    for side, package in packages.items():
        directory = work / side
        directory.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix="staging-", dir=directory) as staging:
            deployed = Path(staging) / "package"
            for name in cfg["speed"]["datasets"]:
                spec = cfg["datasets"][name]
                rows = list(load_rows(root, spec))
                warm = warm_rows(root, cfg["datasets"], name, cfg["speed"])
                for batch in batches:
                    if cases is not None and (name, batch) not in cases:
                        continue
                    dest = directory / (name + f"-b{batch}.json")
                    if dest.exists() and load(dest).get("complete"):
                        continue
                    checkout = directory / ("session-" + uuid.uuid4().hex[:12])
                    checkout.mkdir()
                    if not deployed.exists():
                        bench_package(package, deployed, side, grant, max(batches), 16384)
                    with ExitStack() as stack:
                        socket_path = stack.enter_context(
                            endpoints(
                                settings["muxrt"],
                                [deployed],
                                settings["worker_python"],
                                Path(settings["cache"]),
                                checkout,
                                settings.get("outside_pool_mib", 1280),
                                native=True,
                            )
                        )
                        stack.enter_context(monitor(checkout))
                        profile = dict(
                            kind="engine",
                            socket=str(socket_path),
                            model=load(deployed / "muxrt_model.json")["model"],
                            timeout_s=240,
                            options={"temperature": 0},
                        )
                        windows = stack.enter_context((checkout / "speed-windows.jsonl").open("a"))
                        records = []
                        failed = None
                        start = time.time_ns()
                        try:
                            for group in waves(warm, batch):
                                measure_wave(
                                    profile, group, output_tokens, spec["vocab_sha256"], side, windows
                                )
                            for group in waves(rows, batch):
                                response = measure_wave(
                                    profile, group, output_tokens, spec["vocab_sha256"], side, windows
                                )
                                records.append(
                                    dict(
                                        ids=[r["id"] for r in group],
                                        prefill_s=response["prefill_s"],
                                        decode_s=response["decode_s"],
                                        input_tokens=sum(response["input_tokens"]),
                                        decode_tokens=sum(
                                            n - 1 for n in response["output_tokens"]
                                        ),
                                    )
                                )
                        except Exception as error:
                            detail = (
                                error.read().decode(errors="replace")
                                if hasattr(error, "read")
                                else str(error)
                            )
                            failed = detail
                        stop = time.time_ns()
                        total = defaultdict(float)
                        for record in records:
                            for field in (
                                "input_tokens",
                                "decode_tokens",
                                "prefill_s",
                                "decode_s",
                            ):
                                total[field] += record[field]
                        if records:
                            total["prefill_tok_s"] = (
                                total["input_tokens"] / total["prefill_s"]
                            )
                            total["decode_tok_s"] = (
                                total["decode_tokens"] / total["decode_s"]
                            )
                        save(
                            dest,
                            dict(
                                dataset=name,
                                fixed_grant_mib=grant,
                                batch=batch,
                                expected=len(rows),
                                measured=sum(len(x["ids"]) for x in records),
                                warmup=len(warm),
                                output_tokens=output_tokens,
                                start_ns=start,
                                end_ns=stop,
                                metrics=total,
                                complete=failed is None,
                                error=failed,
                                waves=records,
                            ),
                        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8, 16, 32, 64])
    parser.add_argument("--output-tokens", type=int, default=65)
    args = parser.parse_args()
    run(
        load(args.experiment),
        {"base": args.base, "candidate": args.candidate},
        args.output,
        args.batches,
        args.output_tokens,
    )
