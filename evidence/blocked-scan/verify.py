"""Audit offline graph comparisons against a frozen external token panel."""
import hashlib
import json
import math
from pathlib import Path
import sys


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify(source, suffix):
    samples = [s for s in source["samples"] if s["warmup"] is False]
    check(len(samples) == 24 and all(len(s["ids"]) == 16 for s in samples), "panel size")
    panel = [s["prompt"] + s["ids"][:suffix] for s in samples]
    path = Path(__file__).with_name("continued.json" if suffix else "prompts.json")
    record = json.loads(path.read_bytes())
    raw = (json.dumps(panel, indent=2) + "\n").encode()
    check(hashlib.sha256(raw).hexdigest() == record["panel_sha256"], "panel hash")
    weights = dict(source["local_source_sha256"])
    del weights["tokenizer.json"]
    check(weights == record["weights"] and record["device"] == "cuda", "source or device")
    seen = set()
    for group in record["results"]:
        n = group["length"]
        sizes = group["regions"]
        check(len(sizes) == 18 and min(sizes) > 1 and
              group["nodes"] - sum(sizes) + len(sizes) == group["proposed_nodes"], "graph size")
        check(len(group["samples"]) == 8 and n - suffix in (16, 128, 512), "bucket")
        counts = [0] * 3
        introduced = repaired = 0
        for row in group["samples"]:
            i = row["index"]
            check(0 <= i < len(panel) and i not in seen and len(panel[i]) == n, "sample index")
            seen.add(i)
            changes = []
            for j, key in enumerate(("capture", "rewrite", "combined")):
                item = row[key]
                pos = set(item["changed"])
                check(sorted(pos) == item["changed"] and pos <= set(range(n)), "positions")
                check(item["last_changed"] == (n-1 in pos) and
                      0 <= item["max_absolute"] < math.inf, "logits")
                check(n-1-suffix not in pos, "first prediction differs")
                changes.append(pos)
                counts[j] += sum(p > n-1-suffix for p in pos) if suffix else len(pos)
            a, b, c = changes
            check(a ^ b <= c <= a | b, "inconsistent three-way comparisons")
            window = set(range(n-suffix, n)) if suffix else set(range(n))
            introduced += len((c - a) & window)
            repaired += len((a - c) & window)
        print(path.name, n, *counts, introduced, repaired)
    check(len(seen) == len(panel), "missing rows")


if __name__ == "__main__":
    manifest = json.loads(Path(sys.argv[1]).read_bytes())
    for history in (0, 15):
        verify(manifest, history)
