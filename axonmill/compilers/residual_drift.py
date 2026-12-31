"""Compare matched BF16 residual streams against a mixed text plan."""
import argparse
import json
from pathlib import Path

from .check_weights import digest, unique_object


def require(ok, what):
    if not ok:
        raise ValueError(what)


def parse(line):
    return json.loads(line, object_pairs_hook=unique_object)


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def metadata(stream):
    line = stream.readline(1 << 20)
    require(line.endswith(b"\n"), "missing or oversized trace metadata")
    return parse(line)


def inputs(requests, chunk, context):
    for request in requests:
        ids, suffix = request["input_ids"], request["continuation"]
        limit = request["max_new_tokens"]
        require(type(limit) is int and isinstance(ids, list) and isinstance(suffix, list)
                and len(suffix) + 1 == limit and 0 < len(ids) <= chunk
                and len(ids) + len(suffix) <= context
                and all(type(i) is int and i >= 0 for i in ids + suffix), "invalid history")
        yield "prefill", {"ids": ids, "position": 0}
        for i, token in enumerate(suffix, len(ids)):
            yield "decode", {"ids": [token], "position": i}


def read_row(stream, op, width):
    import numpy as np
    require(canonical(metadata(stream)) == canonical(op), "operation order mismatch")
    data = stream.read(width * 2)
    require(len(data) == width * 2, "truncated BF16 residual")
    raw = np.frombuffer(data, dtype="<u2")
    values = (raw.astype("<u4") << 16).view("<f4").astype(np.float64)
    require(np.isfinite(values).all(), "nonfinite BF16 residual")
    return raw, values


def compare(plan, requests, control, trial):
    import numpy as np
    graph = plan["graph"]
    require(plan["format"] == "axonmill.mixed-text.v1" and isinstance(graph, list) and graph
            and all(isinstance(op, list) and len(op) == 2 and type(op[0]) is int
                    and op[0] >= 0 and isinstance(op[1], str) for op in graph), "invalid graph")
    header = metadata(control)
    other = metadata(trial)
    observers = [item.pop("observer", None) for item in (header, other)]
    require(all(name is None or (isinstance(name, str) and name) for name in observers), "invalid observer")
    require(canonical(header) == canonical(other)
            and header["format"] == "axonmill.residuals.v1"
            and canonical(header["plan"]) == canonical(plan), "trace plan mismatch")
    width = header["width"]
    require(type(width) is int and 0 < width <= 1 << 20, "invalid residual width")
    totals = {}
    steps = []
    for phase, expected in inputs(requests, plan["allocation"]["chunk"], plan["context"]):
        for stream in (control, trial):
            require(canonical(metadata(stream)) == canonical(expected), "input history mismatch")
        # Aggregate sums of squares before normalization to preserve row energy.
        sums = totals.setdefault(phase, np.zeros((len(graph), 4), dtype=np.float64))
        first = None
        for index, op in enumerate(graph):
            a, x = read_row(control, op, width)
            b, y = read_row(trial, op, width)
            changed = int(np.count_nonzero(a != b))
            if changed and first is None:
                first = index
            sums[index] += [1, changed, np.sum(x*x), np.sum((x-y)**2)]
        steps.append({"phase": phase, "position": expected["position"], "first_changed": first})
    require(steps and not control.read(1) and not trial.read(1), "empty or trailing trace")

    def row(op, stats):
        count, changed, reference, error = stats
        return {"op": op, "words": int(count)*width, "changed": int(changed),
                "rmse": float((error/(count*width))**0.5),
                "relative_l2": float((error/reference)**0.5) if reference else None}
    return {**({"observers": observers} if any(observers) else {}), "width": width, "steps": steps,
            "phases": {key: [row(op, values) for op, values in zip(graph, table, strict=True)]
                       for key, table in totals.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "requests", "control", "trial"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with args.control.open("rb") as a, args.trial.open("rb") as b, args.requests.open() as prompts:
        result = compare(parse(args.plan.read_bytes()), map(parse, prompts), a, b)
    result["sha256"] = {k: digest(path) for k, path in vars(args).items()}
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
