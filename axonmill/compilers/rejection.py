"""Offline negative screening. A survivor still needs the complete qualification run."""
import hashlib
import json
from .retention import _references, token, verified_capture


def probes(raw, source, peers, *, history=()):
    """Check disputed positives first. Preserve panel order within each group."""
    labels = json.loads(raw)
    live = [verified_capture(p, labels["tokenizer"]) for p in peers]
    archived = list(history)
    _, _, gold, required, _, _, _ = _references(raw, source, live, (), archived)
    disputed = {r["id"] for report in live + archived for r in report["samples"]
                if r["peer"] != gold[r["id"]]}
    disputed.update(r["id"] for r in source["samples"] if r["token"] != gold[r["id"]])
    rows = []
    for row in labels["rows"]:
        key = row["id"]
        if key not in required:
            continue
        if not row["tokens"] or not isinstance(row["tokens"], list):
            raise ValueError("missing input")
        choices = token(row["choices"])
        if gold[key] not in {labels["letters"][chr(65 + i)] for i in range(choices)}:
            raise ValueError("answer outside choices")
        rows.append((key, tuple(map(token, row["tokens"])), gold[key]))
    if not rows:
        raise ValueError("empty retention set")
    return sorted(rows, key=lambda r: r[0] not in disputed)


def reject(raw, source, peers, generate, *, history=()):
    """Call one fixed plan with token IDs alone. Never accept a plan on this path."""
    rows = probes(raw, source, peers, history=history)
    report = dict(panel_sha256=hashlib.sha256(raw).hexdigest(), required=len(rows))
    for index, (key, prompt, expected) in enumerate(rows, 1):
        if token(generate(prompt)) != expected:
            return dict(report, checked=index, status="rejected", first_loss=key)
    return dict(report, checked=len(rows), status="needs_full_replay")
