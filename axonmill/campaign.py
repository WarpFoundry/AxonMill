"""Full-bank measurement through isolated MuxRT workers with per-sample checkpoints."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import uuid

from .controller import save
from .measure import endpoints, exchange
from .package import package_hashes
from .source import digest, link
from .telemetry import monitor


def load(path):
    return json.loads(path.read_text())


def bench_package(
    package, dest, side, memory, batch, context, bank=False, score_worker=None
):
    manifest = load(package / "muxrt_model.json")
    if dest.exists():
        raise FileExistsError(dest)
    shutil.copytree(package, dest, copy_function=link)
    name = side + "-qualification"
    manifest["model"] = name
    target = manifest["targets"]["cuda"]
    target.update(
        context=context,
        resident_mib={"$device": memory - 512, "cpu:0": 4096},
        work_mib={"$device": 256},
        session_mib={"$device": 256},
    )
    runtime = load(dest / "runtime.json")
    runtime["max_batch"] = batch
    save(dest / "runtime.json", runtime)
    if bank:
        shutil.copyfile(
            score_worker or Path(__file__).parent / "runtime/bank_worker.py",
            dest / "bank_worker.py",
        )
        save(dest / "bank.json", {"side": side})
        manifest["tasks"].append("bank-score")
        manifest["files"].extend(["bank_worker.py", "bank.json"])
        manifest["entrypoint"] = "bank_worker:build"
    save(dest / "muxrt_model.json", manifest)
    return dest


def scored(path):
    if not path.exists():
        return set()
    with path.open("rb+") as f:
        ids = set()
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                f.truncate(offset)
                break
            ids.add(json.loads(line)["id"])
    return ids


def entries(files):
    for bank, path in files.items():
        with path.open("rb") as f:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                row = json.loads(line)
                if row.get("render_error"):
                    raise ValueError(
                        f"{row['id']} failed rendering: {row['render_error']}"
                    )
                yield len(row["input_ids"]), bank, offset, row["id"]


class WorkerLost(RuntimeError):
    def __init__(self, group):
        self.ids = tuple(r[3] for r in group)
        super().__init__("MuxRT lost a scoring worker")


class PairedCapacityError(RuntimeError):
    def __init__(self, group):
        self.group = group
        super().__init__("the measured input exhausted a paired worker grant")


def run_quality(exp, base, candidate, files, work, token_budget=3072):
    from .serial_quality import recover

    work.mkdir(exist_ok=True, parents=True)
    statement = dict(
        packages={
            k: package_hashes(v) for k, v in (("base", base), ("candidate", candidate))
        },
        files={k: digest(v) for k, v in files.items()},
        environment=exp["environment"],
        worker=digest(
            exp["settings"].get("score_worker")
            or Path(__file__).parent / "runtime/bank_worker.py"
        ),
        token_budget=token_budget,
    )
    stamp = work / "identity.json"
    if (not stamp.exists() and (work / "scores.jsonl").exists()) or (
        stamp.exists() and load(stamp) != statement
    ):
        raise ValueError("full-bank inputs changed; use a new directory")
    save(stamp, statement)
    bound = work / "paired-capacity.json"
    previous = load(bound) if bound.exists() else {}
    ceiling = previous.get("max_positions") if previous.get("version") == 2 else None
    retried = set()
    while True:
        try:
            pending = paired_quality(
                exp, base, candidate, files, work, token_budget, ceiling
            )
            break
        except WorkerLost as error:
            if error.ids in retried:
                recover(exp, base, candidate, files, work, set(error.ids))
            else:
                retried.add(error.ids)
        except PairedCapacityError as error:
            # Retry only the offending wave with a dedicated worker, then continue
            # batching shorter records. A long prompt must not serialize the whole bank.
            if len(error.group) == 1:
                ceiling = error.group[0][0] - 1
                save(bound, {"version": 2, "max_positions": ceiling})
            recover(exp, base, candidate, files, work, {r[3] for r in error.group})
    if pending:
        recover(exp, base, candidate, files, work, pending)
    if scored(work / "scores.jsonl") != {r[3] for r in entries(files)}:
        raise ValueError("incomplete coverage after replay")


def paired_quality(exp, base, candidate, files, work, token_budget=3072, ceiling=None):
    index = sorted(entries(files))
    by_id = {r[3] for r in index}
    if len(by_id) != len(index):
        raise ValueError("duplicate sample ID")
    output = work / "scores.jsonl"
    done = scored(output)
    if not done <= by_id:
        raise ValueError("scores reference unknown rows")
    # Bucket by length to reduce padding; the checkpoint retains each original ID.
    from .coverage import named_panels

    priority = {
        rid
        for ids in named_panels(Path(exp["settings"]["rsi"])).values()
        for rid in ids
    }
    todo = sorted(
        (r for r in index if r[3] not in done),
        key=lambda r: (r[3] not in priority, r[0]),
    )
    deferred = {r[3] for r in todo if ceiling is not None and r[0] > ceiling}
    todo = [r for r in todo if r[3] not in deferred]
    if not todo:
        return deferred
    settings = exp["settings"]
    directory = work / ("session-" + uuid.uuid4().hex[:12])
    directory.mkdir()
    with (
        TemporaryDirectory(dir="/dev/shm", prefix="axonmill-score-") as transfer,
        ExitStack() as stack,
    ):
        packages = [
            bench_package(
                p,
                directory / s,
                s,
                settings.get("score_pair_grant_mib", 7040),
                32,
                262144,
                True,
                settings.get("score_worker"),
            )
            for s, p in (("base", base), ("candidate", candidate))
        ]
        socket = stack.enter_context(
            endpoints(
                settings["muxrt"],
                packages,
                settings["worker_python"],
                Path(settings["cache"]),
                directory,
                settings.get("outside_pool_mib", 1280),
                native=True,
                worker_env={"AXONMILL_SCORE_TRANSFER": transfer},
            )
        )
        stack.enter_context(monitor(directory))
        streams = {k: stack.enter_context(v.open("rb")) for k, v in files.items()}
        sink = stack.enter_context(output.open("a", buffering=1))

        def measure(group):
            rows = []
            for _, bank, offset, _ in group:
                f = streams[bank]
                f.seek(offset)
                rows.append(json.loads(f.readline()))
            payload = dict(input_ids=[r["input_ids"] for r in rows])
            try:
                results = [
                    exchange(
                        socket,
                        dict(
                            id=uuid.uuid4().hex,
                            model=s + "-qualification",
                            task="bank-score",
                            input=payload,
                        ),
                    )["ok"]
                    for s in ("base", "candidate")
                ]
            except RuntimeError as error:
                if "worker closed its reply channel" in str(error):
                    raise WorkerLost(group) from error
                if not any(
                    term in str(error).lower()
                    for term in (
                        "memory exhausted",
                        "out of memory",
                        "memory_exhausted",
                        "outofmemory",
                    )
                ):
                    raise
                raise PairedCapacityError(group) from error
            a, b = results
            if (
                a["identity"] != b["identity"]
                or a["vocab"] != b["vocab"]
                or a["positions"] != sum(g[0] for g in group)
                or len(b["sample_kl"]) != len(rows)
            ):
                raise ValueError("full-bank alignment failed")
            for (n, bank, _, _), row, kl in zip(group, rows, b["sample_kl"]):
                tags = {
                    k: row[k]
                    for k in ("id", "source", "domain", "profile", "episode_id", "view")
                    if k in row
                }
                sink.write(
                    json.dumps(
                        dict(**tags, bank=bank, positions=n, kl=kl), allow_nan=False
                    )
                    + "\n"
                )

        group = []
        for record in todo:
            if group and (
                (len(group) + 1) * max(record[0], max(r[0] for r in group))
                > token_budget
                or len(group) >= 32
            ):
                measure(group)
                group = []
            group.append(record)
        if group:
            measure(group)
    return deferred


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run_quality(
        load(args.experiment),
        args.base,
        args.candidate,
        {k: args.bank / (k + ".jsonl") for k in ("flat", "agent")},
        args.output,
    )
