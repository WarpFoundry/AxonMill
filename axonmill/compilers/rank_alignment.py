"""Measure greedy disagreements that cannot be repaired by changing tie policy."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from .retention import score, screen, token, verified_capture


def gaps(pairs, width, *, peer=False):
    values = {}
    for key, value in pairs:
        if (token(key) in values or type(value) not in (int, float)
                or not math.isfinite(value) or (peer and value > 0)):
            raise ValueError("invalid ranked score")
        values[key] = value
    if width < 2 or len(values) != width or pairs != sorted(pairs, key=lambda p: (-p[1], p[0])):
        raise ValueError("expected complete sorted ranking")
    return {i: pairs[0][1] - x for i, x in values.items()}


def compare(raw, source, live, history, candidate, native, peer):
    """Compare top-k gaps, invariant to the log-softmax offset. Never promote a plan."""
    gate = screen(raw, source, live, {"plan": candidate}, history=history)
    for capture in live:
        verified_capture(capture, candidate["tokenizer"])
    rows = live[0]["samples"]
    n = len(rows)
    if len(native) != 2*n or len(peer) != 2*n or native[:n] != native[n:][::-1]:
        raise ValueError("missing or unstable native ranking or incomplete peer capture")
    width = len(native[0])
    for ranking in native[n:]:
        gaps(ranking, width)
    lost = set(gate["candidates"]["plan"]["lost"])
    drift, misses = [], []
    local_ties = peer_ties = nonfirst = disagreements = separated = 0
    for j, row in enumerate(rows):
        key = row["id"]
        local = gaps(native[j], width)
        choice = candidate["answers"][j]["token"]
        if choice != native[j][0][0]:
            raise ValueError("native scores disagree with greedy first-ID output")
        for event in (peer[j], peer[-1-j]):
            top = event["top"]
            values = gaps(top, width, peer=True)
            if (token(event["token"]) != row["peer"] or values.get(row["peer"]) != 0
                    or score(event["lp"]) != top[0][1]):
                raise ValueError("peer score or choice disagrees with greedy capture")
        event = peer[j]
        if event["lp"] != row["peer_logprob"]:
            raise ValueError("peer forward score changed since service measurement")
        if event != peer[-1-j]:
            drift.append(key)
        peer_gap = gaps(event["top"], width, peer=True)
        local_ties += native[j][0][1] == native[j][1][1]
        peer_ties += event["top"][0][1] == event["top"][1][1]
        nonfirst += event["token"] != event["top"][0][0]
        if choice != row["peer"]:
            disagreements += 1
            separated += local.get(row["peer"], max(local.values())) > 0
        if key in lost:
            answer = row["answer"]
            # An omitted token could still tie at a truncated top-k boundary.
            misses.append(dict(id=key, local_gap=local.get(answer), peer_gap=peer_gap.get(answer),
                               local_floor=max(local.values()), peer_floor=max(peer_gap.values())))
    return dict(panel_sha256=gate["panel_sha256"], rows=n, width=width, lost=misses,
                strict_losses=[m["id"] for m in misses
                               if (m["local_floor"] if m["local_gap"] is None else m["local_gap"]) > 0],
                native_ties=local_ties, peer_ties=peer_ties, peer_nonfirst=nonfirst,
                disagreements=disagreements, strict_disagreements=separated,
                peer_reverse_drift=drift)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "source", "candidate", "native", "peer"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--live", type=Path, action="append", required=True)
    parser.add_argument("--history", type=Path, action="append", default=[])
    args = parser.parse_args()

    def read(path):
        return json.loads(path.read_bytes())

    def lines(path):
        return [json.loads(line) for line in path.read_bytes().splitlines()]

    result = compare(args.panel.read_bytes(), read(args.source), list(map(read, args.live)),
                     list(map(read, args.history)), read(args.candidate), lines(args.native), lines(args.peer))
    result["ranking_sha256"] = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.native, args.peer)]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
