"""Check simultaneous graph requests and measured session width."""
from dataclasses import dataclass

from .strategies import Candidate


@dataclass(frozen=True, kw_only=True)
class BurstCandidate(Candidate):
    p95_speedup: float
    width: int


def validate(report):
    if report["scheduler"] not in ("round-robin", "interactive", "interactive-resident", "interactive-measured"):
        raise ValueError("unsupported host scheduler")
    profiles = report["profiles"]
    if not profiles or any(len(group) != len(profiles) for group in report["cases"].values()):
        raise ValueError("missing burst profiles")
    matrix = report["schema"] == "matrix-replay-v1"
    turns = set()
    limit = report["artifacts"]["original"].get("max_iterations") if matrix else None
    if limit is not None and (type(limit) is not int or not 2 <= limit < 2**32):
        raise ValueError("invalid matrix iteration bound")
    if matrix:
        low, high = report["artifacts"]["original"]["row_range"]
        if type(low) is not int or type(high) is not int or not 1 <= low < high <= 262144:
            raise ValueError("invalid row range")
    shapes = set()
    covered = set()
    for item in profiles:
        count, lengths = item.get("generated"), item["lengths"]
        if ((not matrix and (type(count) is not int or count < 2)) or not isinstance(lengths, list) or len(lengths) < 2
                or any(type(n) is not int or n < 1 for n in lengths)):
            raise ValueError("invalid burst profile")
        if matrix:
            fields = {"lengths"}
            if limit:
                fields.add("iterations")
                counts = item.get("iterations")
                if (not isinstance(counts, list) or len(counts) != len(lengths)
                        or any(type(n) is not int or not 1 <= n <= limit for n in counts)):
                    raise ValueError("invalid iteration counts")
                turns.update(counts)
            if (set(item) != fields or len(set(lengths)) < 2
                    or min(lengths) < low or max(lengths) > high):
                raise ValueError("invalid matrix profile")
            covered.update(lengths)
        shapes.add((count, tuple(lengths)))
    if limit and (1 not in turns or len(turns) < 2):
        raise ValueError("missing iteration coverage")
    if matrix and (not {low, high} <= covered or len(covered) < min(3, high-low+1)):
        raise ValueError("missing matrix boundary or interior")
    if len(shapes) < 2:
        raise ValueError("expected diverse bursts")


def width(item, base):
    n, slot = item["width"], item["slot_mib"]
    if (type(n) is not int or not 1 <= n <= 8 or base["width"] != 1
            or type(slot) is not int or slot < 1 or slot != base["slot_mib"]
            or n*slot != item["session_mib"] or item["graph_sha256"] != base["graph_sha256"]):
        raise ValueError("inconsistent graph, width or aggregate session reservation")
    return n


def statistics(row, profiles, width):
    """Return nearest-rank P95 per mix and actual participation in each phase."""
    percentiles = []
    full = True
    for profile, times, groups, peaks in zip(profiles, row["latency_ns"], row["completion_ns"],
                                            row["bindings"], strict=True):
        count = len(profile["lengths"])
        if set(peaks) != ({"prefill", "decode"} if "generated" in profile else {"forward"}):
            raise ValueError("missing phase bindings")
        for observed in peaks.values():
            if type(observed) is not int or not (observed == 0 or 2 <= observed <= min(width, count)):
                raise ValueError("invalid grouped call width")
            if width > 1 and observed != width:
                full = False
        values = []
        for elapsed, arrivals in zip(times, groups, strict=True):
            if (len(arrivals) != count or any(type(n) is not int or n <= 0 for n in arrivals)
                    or sorted(arrivals) != arrivals or arrivals[-1] != elapsed):
                raise ValueError("incomplete or inconsistent completion times")
            values.extend(arrivals)
        percentiles.append(sorted(values)[(95*len(values)-1)//100])
    return percentiles, full
