"""Select disjoint deterministic subsets of the existing RSI token panels."""

from collections import defaultdict
import gzip
import hashlib
import json


def read(path):
    with gzip.open(path, "rt") as data:
        return list(map(json.loads, data))


def emit_panel(root, directory, offset=0, batches=None, rendered=None):
    batches = batches or [1]
    if not batches or min(batches) < 1 or max(batches) > 4 or offset < 0:
        raise ValueError("built-in panels support batch sizes one through four")
    directory.mkdir(parents=True, exist_ok=True)
    quality = (
        [] if rendered is not None else read(root / "datasets/quality-quick.jsonl.gz")
    )
    throughput = (
        read(root / "datasets/throughput-v0.2.0/longbench.jsonl.gz")
        if rendered is None
        else list(
            map(json.loads, (directory / "longbench.jsonl").read_text().splitlines())
        )
    )
    fingerprint = json.loads((root / "evaluation.example.json").read_text())[
        "datasets"
    ]["quality-quick"]["vocab_sha256"]

    if rendered is not None:
        fingerprint = rendered[1]

    def save(name, rows):
        path = directory / (name + ".jsonl")
        path.write_text(
            "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
        )
        return dict(path=str(path.resolve()), vocab_sha256=fingerprint)

    def key(row):
        return hashlib.sha256(row.get("id", row.get("uid")).encode()).digest()

    groups = defaultdict(list)
    for row in sorted(quality, key=key):
        if len(row["input_ids"]) <= 1024:
            groups[row["domain"]].append(row)
    dev = []
    confirm = []
    for group in groups.values():
        selection = min(group, key=lambda r: len(r["input_ids"]))
        dev.append(selection)
        confirm.extend(r for r in group if r is not selection)
    timed = [r for r in sorted(throughput, key=key) if r["split"] == "test"]
    timed = timed[offset:]
    if len(timed) < 21:
        raise ValueError("insufficient distinct speed prompts at the requested offset")
    warm = [r for r in throughput if r["split"] == "warmup"][: max(batches)]

    def prompt(r, n=None):
        return {
            "id": r["uid"],
            "input_ids": (r["screen_ids"] if "screen_ids" in r else r["input_ids"][:n])
            if n
            else r["excerpt_ids"],
        }

    panels = {}
    for i, (phase, rows, count, repeats) in enumerate(
        [("search", dev, max(2, max(batches)), 2), ("confirm", confirm, 4, 3)]
    ):
        data = {
            **({"quality": save(phase + "-quality", rows)} if rendered is None else {}),
            "warm": save("warm", [prompt(r) for r in warm]),
            "short": save(
                phase + "-short", [prompt(r) for r in timed[i * 12 : i * 12 + count]]
            ),
            "long": save(
                phase + "-long",
                [prompt(r, 1024) for r in timed[i * 12 + 5 : i * 12 + 5 + count]],
            ),
        }
        panels[phase] = dict(
            datasets=data,
            batches=batches,
            speed_sets=["short", "long"],
            repeats=repeats,
            output_tokens=9 if i == 0 else 17,
        )
    return panels
