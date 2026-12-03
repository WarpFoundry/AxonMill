"""Freeze a stratified message panel before benchmarking longer generation budgets."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("samples", "output", "exclude"):
        parser.add_argument(name, type=Path, nargs="+" if name == "exclude" else None)
    parser.add_argument("--per-source", type=int, default=8)
    args = parser.parse_args()
    known = {json.loads(line)["id"] for path in args.exclude for line in path.read_text().splitlines()}
    buckets = {name: [] for name in ("MMLU-Pro", "MBPP", "CMRC2018", "CrossWOZ")}
    with args.samples.open() as source:
        for line in source:
            row = json.loads(line)
            if row["source"] not in buckets or row["id"] in known:
                continue
            messages = row["messages"][:row["target_message_index"]]
            if not messages or not all(m["role"] in ("user", "assistant", "system") for m in messages):
                continue
            # A shared character bound keeps long responses inside the edge context
            # even for a tokenizer with less coverage of Chinese text.
            if sum(len(m["content"]) for m in messages) > 480:
                continue
            rank = sha256(("muxrt-256-v1/" + row["id"]).encode()).digest()
            buckets[row["source"]].append((rank, dict(id=row["id"], source=row["source"], messages=messages)))
    with args.output.open("x") as stream:
        for rows in buckets.values():
            if len(rows) < args.per_source:
                raise ValueError("not enough eligible prompts in this source")
            for _, row in sorted(rows, key=lambda pair: pair[0])[:args.per_source]:
                print(json.dumps(row, ensure_ascii=False), file=stream)


if __name__ == "__main__":
    main()
