"""Score long contexts by giving each MuxRT model the entire device in turn."""

from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import uuid

from .campaign import bench_package, entries, load, scored
from .measure import endpoints, exchange
from .telemetry import monitor


def recover(exp, base, candidate, files, work, only_ids=None):
    output = work / "scores.jsonl"
    done = scored(output)
    pending = [
        r
        for r in sorted(entries(files))
        if r[3] not in done and (only_ids is None or r[3] in only_ids)
    ]
    settings = exp["settings"]
    # Keep at most about a million positions of teacher observations on disk at once.
    start = 0
    with ExitStack() as stack:
        streams = {k: stack.enter_context(v.open("rb")) for k, v in files.items()}
        sink = stack.enter_context(output.open("a", buffering=1))
        while start < len(pending):
            stop = start
            total = 0
            while stop < len(pending) and total < 1_000_000:
                total += pending[stop][0]
                stop += 1
            group = pending[start:stop]
            with TemporaryDirectory(prefix="teacher-", dir=work) as transfer:
                shared = Path(transfer)
                for side, package in (("base", base), ("candidate", candidate)):
                    directory = work / ("serial-" + side + "-" + uuid.uuid4().hex[:12])
                    directory.mkdir()
                    staged = bench_package(
                        package,
                        directory / "package",
                        side,
                        settings.get("serial_grant_mib", 13824),
                        1,
                        262144,
                        True,
                        settings.get("score_worker"),
                    )
                    with (
                        endpoints(
                            settings["muxrt"],
                            [staged],
                            settings["worker_python"],
                            Path(settings["cache"]),
                            directory,
                            settings.get("outside_pool_mib", 1280),
                            native=True,
                            worker_env={"AXONMILL_SCORE_TRANSFER": transfer},
                        ) as socket,
                        monitor(directory),
                    ):
                        for index, (positions, bank, offset, rid) in enumerate(group):
                            stream = streams[bank]
                            stream.seek(offset)
                            row = json.loads(stream.readline())
                            stored = shared / str(index)
                            if side == "candidate":
                                for name in ("ids", "logp", "identity"):
                                    (stored / name).replace(shared / name)
                            result = exchange(
                                socket,
                                dict(
                                    id=uuid.uuid4().hex,
                                    model=side + "-qualification",
                                    task="bank-score",
                                    input=dict(input_ids=[row["input_ids"]]),
                                ),
                            )["ok"]
                            if result["positions"] != positions:
                                raise ValueError(
                                    f"long-context score length mismatch: {rid}"
                                )
                            if side == "base":
                                stored.mkdir()
                                for name in ("ids", "logp", "identity"):
                                    (shared / name).replace(stored / name)
                                (stored / "receipt.json").write_text(json.dumps(result))
                            else:
                                ref = load(stored / "receipt.json")
                                if any(
                                    ref[k] != result[k]
                                    for k in ("vocab", "identity", "positions")
                                ):
                                    raise ValueError(
                                        f"long-context alignment failed: {rid}"
                                    )
                                tags = {
                                    k: row[k]
                                    for k in (
                                        "id",
                                        "source",
                                        "domain",
                                        "profile",
                                        "episode_id",
                                        "view",
                                    )
                                    if k in row
                                }
                                sink.write(
                                    json.dumps(
                                        dict(
                                            **tags,
                                            bank=bank,
                                            positions=positions,
                                            kl=result["sample_kl"][0],
                                        ),
                                        allow_nan=False,
                                    )
                                    + "\n"
                                )
            start = stop
