"""Audit two interleaved graph decoders under separate and shared CUDA processes."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import median

from .select_batch import digest
from .select_decoder import tokens


def positive(x):
    if type(x) is not int or x <= 0:
        raise ValueError("expected positive integer")
    return x


def receipt(record, expected):
    if (record["backend"] != "cuda-private-async" or positive(record["peak_mib"]) != expected
            or not positive(record["used_bytes"]) <= positive(record["high_water_bytes"])
            <= positive(record["pool_limit_bytes"]) <= positive(record["backed_bytes"])
            <= positive(record["driver_mib"]) << 20 or record["driver_mib"] > expected):
        raise ValueError("unconfirmed fixed pool")
    return record["driver_mib"]


def summarize(trial, models, decode, shared, credit):
    if trial["shared"] is not shared:
        raise ValueError("expected separate, shared, shared, separate")
    grants = [positive(models[key]["peak_mib"]) for key in "ab"]
    if shared:
        grants = [sum(grants)-credit]
    driver = sum(receipt(r, g) for r, g in zip(trial["receipts"], grants, strict=True))
    for key, other in (("a", "b"), ("b", "a")):
        survivor = trial["survivors"][key]
        tokens(survivor[other], decode+1, models[other]["vocab"])
        if survivor != {other: models[other]["ids"]}:
            raise ValueError("cancellation changed surviving session")

    rows = trial["samples"]
    if len(rows) < 4 or len(rows) % 2:
        raise ValueError("expected balanced request pairs")
    elapsed = []
    for i, row in enumerate(rows):
        if (row["order"] != ("ba" if i % 2 else "ab") or set(row["steps_ns"]) != {"a", "b"}
                or set(row["ids"]) != {"a", "b"}):
            raise ValueError("invalid interleaving")
        busy = 0
        for key, model in models.items():
            tokens(row["ids"][key], decode+1, model["vocab"])
            if row["ids"][key] != model["ids"] or len(row["steps_ns"][key]) != decode+1:
                raise ValueError("changed output or step count")
            busy += sum(positive(x) for x in row["steps_ns"][key])
        if positive(row["elapsed_ns"]) < busy:
            raise ValueError("overlapping serial turns")
        elapsed.append(row["elapsed_ns"])

    phases = {}
    for key in models:
        turns = [row["steps_ns"][key] for row in rows]
        phases[key] = dict(prefill_ms=median(t[0] for t in turns)/1e6,
                           decode_ms=median(sum(t[1:]) for t in turns)/1e6)
    return dict(shared=shared, pairs=len(rows), grant_mib=sum(grants), driver_mib=driver,
                median_ms=median(elapsed)/1e6, p95_ms=sorted(elapsed)[(95*len(rows)-1)//100]/1e6,
                generated_per_second=2*(decode+1)*len(rows)*1e9/sum(elapsed), phases=phases)


def audit(report):
    models = report["models"]
    decode = positive(report["decode"])
    credit = report["credit_mib"]
    if (report["task"] != "resident-graph-abba" or not isinstance(report["hardware"], str)
            or not report["hardware"].strip() or set(models) != {"a", "b"}
            or positive(report["length"]) > 512 or decode > 16 or type(credit) is not int or credit not in (0, 192)
            or models["a"]["weights_sha256"] == models["b"]["weights_sha256"]):
        raise ValueError("invalid resident graph comparison")
    digest(report["host_sha256"])
    digest(report["probe_sha256"])
    for model in models.values():
        for key in ("manifest_sha256", "graph_sha256", "weights_sha256", "worker_sha256"):
            digest(model[key])
        if (positive(model["outside_mib"]) != 192 or positive(model["session_mib"])+384 >= positive(model["peak_mib"])
                or positive(report["token_start"])+report["length"] > positive(model["vocab"])):
            raise ValueError("invalid model envelope")
        tokens(model["ids"], decode+1, model["vocab"])
    panels = [summarize(t, models, decode, shared, credit)
              for t, shared in zip(report["trials"], (False, True, True, False), strict=True)]
    if len({r["pairs"] for r in panels}) != 1:
        raise ValueError("changed pair count")
    comparisons = [dict(median_speedup=a["median_ms"]/b["median_ms"],
                        p95_speedup=a["p95_ms"]/b["p95_ms"],
                        throughput_ratio=b["generated_per_second"]/a["generated_per_second"],
                        driver_saved_mib=a["driver_mib"]-b["driver_mib"],
                        slower_phases=[f"{key}.{phase}" for key in models for phase in ("prefill_ms", "decode_ms")
                                       if b["phases"][key][phase] > a["phases"][key][phase]])
                   for a, b in ((panels[0], panels[1]), (panels[3], panels[2]))]
    return dict(panels=panels, comparisons=comparisons)


def compare(plain, reduced):
    binding = {k: v for k, v in plain.items() if k not in ("trials", "credit_mib")}
    if (plain["credit_mib"] != 0 or reduced["credit_mib"] != 192 or
            binding != {k: v for k, v in reduced.items() if k not in ("trials", "credit_mib")}):
        raise ValueError("different resident graph bindings or budget order")
    full, compact = audit(plain), audit(reduced)
    if full["panels"][0]["pairs"] != compact["panels"][0]["pairs"]:
        raise ValueError("different sample counts")
    # The fixed-budget trial checks that timing gains also hold without
    # reducing the grant. Do not turn an offline result into a live route.
    pairs = full["comparisons"] + compact["comparisons"]
    faster = all(min(c["median_speedup"], c["p95_speedup"], c["throughput_ratio"]) > 1
                 and not c["slower_phases"] for c in pairs)
    smaller = all(c["driver_saved_mib"] > 0 for c in compact["comparisons"])
    return dict(binding=binding, full=full, compact=compact,
                repeated_speedup=faster, reduced_driver_memory=smaller)


def read(path):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as stream:
        return json.load(stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plain", type=Path)
    parser.add_argument("reduced", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(read(args.plain), read(args.reduced)),
                     indent=2, allow_nan=False))
