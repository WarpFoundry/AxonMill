"""Diagnose greedy choices at a BF16 classifier boundary without changing execution."""
import math
import struct

from .ablation import _panel
from .cross_checkpoint import digest, reverse_drift
from .retention import token


def _bits(value):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("expected a finite classifier score")
    try:
        return struct.unpack(">I", struct.pack(">f", value))[0]
    except OverflowError as exc:
        raise ValueError("score outside FP32 range") from exc


def _winner(group, expected):
    """Check round-to-nearest-even on the original FP32 bit pattern."""
    if not group or len(group) >= 16 or token(group[0][0]) != expected:
        raise ValueError("truncated, missing or mismatched BF16 winner")
    top = _bits(group[0][1])
    last = -1
    best = -math.inf
    for key, rounded, value in group:
        bits = _bits(value)
        high = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
        if token(key) <= last or _bits(rounded) != top or high << 16 != top:
            raise ValueError("invalid tie order or BF16 rounding")
        last = key
        actual = struct.unpack(">f", struct.pack(">I", bits))[0]
        if actual > best:
            winner, best = key, actual
    return winner


def evaluate(raw, checkpoint, baseline, capture, groups, peers):
    """Compare one global secondary key with the measured BF16 selection."""
    if capture["checkpoint_sha256"] != digest(checkpoint) or not peers:
        raise ValueError("wrong checkpoint or missing peer")
    sha, base, (observed, *history), measure = _panel(raw, baseline, peers[0], capture, *peers)
    count = len(base)
    if observed != base or reverse_drift(capture) or any(
        a["score"] != b["score"] or "reverse_score" not in b
        for a, b in zip(baseline["rows"], capture["rows"], strict=True)
    ):
        raise ValueError("instrumentation changed the native capture")
    if len(groups) != 2 * count or groups[:count] != groups[count:][::-1]:
        raise ValueError("missing or unstable reverse rankings")
    projected = {key: _winner(group, base[key])
                 for key, group in zip(base, groups[:count], strict=True)}
    required = {row["id"]: row["answer"] for row in baseline["rows"]
                if any(p[row["id"]] == row["answer"] for p in history)}

    strict = [key for key, group in zip(base, groups[:count], strict=True)
              if key in required and required[key] not in {row[0] for row in group}]

    def metrics(choices):
        return dict(**measure(choices), required_losses=[
            key for key, label in required.items() if choices[key] != label])

    return dict(panel=sha, checkpoint=checkpoint, probe=digest(capture["worker_sha256"]),
                questions=count, tied=sum(len(g) > 1 for g in groups[:count]),
                required_below_max=strict,
                native=metrics(base), hypothetical=metrics(projected))
