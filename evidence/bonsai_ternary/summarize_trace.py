"""Summarize device activity between the first and last recorded GPU event."""
import argparse
import json
from pathlib import Path


def summarize(path):
    events = []
    for line in path.read_text().splitlines():
        start, end, name = line.split("\t")
        events.append((int(start), int(end), name))
    events.sort()
    last = events[0][0]
    gap = projection = packing = count = 0
    for start, end, name in events:
        if end < start:
            raise ValueError(f"invalid activity timestamp in {path}")
        gap += max(0, start - last)
        last = max(last, end)
        if any(key in name for key in ("mul_mat_vec_pq2_0_mc", "internal5gemvx",
                                       "wmma_tensorop_bf16_s161616gemm", "gemmSN_TN_kernel")):
            projection += end - start
            count += 1
        elif "pack_activations" in name:
            packing += end - start
    span = last - events[0][0]
    if count != 197:
        raise ValueError(f"check projection kernel classification in {path}")
    return dict(trace=path.stem, device_events=len(events), projection_calls=count,
                span_ms=span / 1e6, active_ms=(span - gap) / 1e6, gap_ms=gap / 1e6,
                projection_ms=projection / 1e6, activation_pack_ms=packing / 1e6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    results = [summarize(p) for p in sorted(args.directory.glob("*-b*-r*.tsv"))]
    if len(results) != 12:
        raise ValueError("expected three traces for each package and batch size")
    print(json.dumps(results, indent=2))
