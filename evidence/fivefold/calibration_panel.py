"""Build a source-balanced training panel disjoint from frozen speed and fidelity records."""

import argparse
from collections import defaultdict, deque
import hashlib
import json
from pathlib import Path

from axonmill.fullbank import configure, project, render_job
from axonmill.source import digest


def order(identity):
    return hashlib.sha256(("axonmill-calibration-v1/" + identity).encode()).digest()


def read_training_bank(directory, run, bank):
    path = directory / f"{bank}.jsonl"
    manifest = json.loads((directory / "manifest.json").read_text())
    checksum = digest(path)
    if checksum != manifest["banks"][bank]["sha256"]:
        raise ValueError("additional calibration inputs changed")
    for phase in ("search", "confirm"):
        source = run / "fidelity-panels" / f"{phase}-{bank}.jsonl"
        if digest(source) != manifest["excluded_panels"]["fidelity-panels/" + source.name]:
            raise ValueError("additional calibration used a different evaluation split")
    return list(map(json.loads, path.read_text().splitlines())), checksum


def prepare(rsi, run, dest, count):
    panels = sorted((run/"fidelity-panels").glob("*.jsonl")) + sorted((run/"panels").glob("*.jsonl"))
    excluded, token_hashes = set(), set()
    def signature(ids):
        return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).digest()
    for path in panels:
        with path.open() as stream:
            for row in map(json.loads,stream):
                rid = row.get("id") or row["uid"]
                excluded.update([rid, row.get("episode_id", rid)])
                token_hashes.add(signature(row["input_ids"]))
    sources = {"flat":rsi/"samples.jsonl", "agent":rsi/"agentic/trajectories.jsonl"}
    blocked_groups = set()
    for path in sources.values():
        with path.open() as stream:
            for row in map(json.loads,stream):
                if row["id"] in excluded:
                    blocked_groups.add(row["group_id"])
    selected_groups = set()
    checkpoint = run/"packages/base/checkpoint"
    configure(rsi, checkpoint)
    dest.mkdir(exist_ok=False,parents=True)
    audit = {}
    for bank, path in sources.items():
        pools = defaultdict(list)
        with path.open() as stream:
            for row in map(json.loads,stream):
                if row["profile"] == "development" and row["id"] not in excluded and row["group_id"] not in blocked_groups:
                    pools[row["source"]].append(row)
        queues = [deque(sorted(pools[s],key=lambda r:order(r["id"]))) for s in sorted(pools)]
        seq = []
        file = dest / f"{bank}.jsonl"
        with file.open("x") as output:
            while len(seq) < count and any(queues):
                for pool in queues:
                    while pool:
                        raw = pool.popleft()
                        group = raw["group_id"]
                        if group in selected_groups:
                            continue
                        choices = sorted((s["id"] for s in project((bank, raw))),key=order)
                        if not choices:
                            continue
                        row, = render_job((bank, raw), {choices[0]})
                        if "render_error" in row:
                            raise ValueError(f"cannot render calibration record {row['id']}")
                        key = signature(row["input_ids"])
                        if key in token_hashes:
                            continue
                        token_hashes.add(key)
                        selected_groups.add(group)
                        output.write(json.dumps(row,separators=(",",":"))+"\n")
                        seq.append(dict(id=row["id"], group=group, source=raw["source"]))
                        break
                    if len(seq) == count:
                        break
        if len(seq) != count:
            raise ValueError(f"not enough independent development groups in {bank}")
        audit[bank] = dict(ids=seq, sha256=digest(file), source_sha256=digest(path))
    summary = dict(banks=audit, excluded_panels={p.parent.name+"/"+p.name:digest(p) for p in panels},
                   tokenizer={p.name:digest(p) for p in checkpoint.iterdir() if "tokenizer" in p.name or "template" in p.name},
                   renderer={p.name:digest(p) for p in (rsi/"render.py",rsi/"agentic/replay.py")},
                   profiles=["development"], excluded_raw_groups=len(blocked_groups))
    (dest/"manifest.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("rsi", "run", "output"):
        p.add_argument(field,type=Path)
    p.add_argument("--count",type=int,default=128)
    a=p.parse_args()
    prepare(a.rsi,a.run,a.output,a.count)
