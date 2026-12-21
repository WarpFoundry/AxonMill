"""Screen measured prefill plans for one prompt length. No engine imports."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def positive(x):
    if type(x) not in (int, float) or not math.isfinite(x) or x <= 0:
        raise ValueError("expected a positive finite measurement")
    return x


def measure(report, length):
    identity = report["identity"]
    rows = identity["prefill_rows"]
    if type(rows) is not int or not 1 <= rows <= min(report["capacity"], 512):
        raise ValueError("invalid prefill block")
    key = {k: report[k] for k in ("hardware", "capacity", "prompts_sha256", "seed",
                                  "generated", "nvml_poll_ms")}
    for k in ("weights_sha256", "checkpoint_sha256", "config_sha256",
              "worker_sha256", "graph_without_prefill_rows_sha256"):
        key[k] = identity[k]
    runs = report["runs"]
    engine = report.get("reference_engine", "vllm")
    if engine not in ("vllm", "sglang") or [r["engine"] for r in runs] != ["muxrt", engine, engine, "muxrt"]:
        raise ValueError("expected ABBA measurements")
    for field in ("host_sha256", "sdk_sha256", "tokenizer_sha256"):
        key[field] = report.get(field)
    if "device_sha256" in report:
        key["device_sha256"] = report["device_sha256"]
    native = [r.get("runtime") for r in (runs[0], runs[3])]
    if native[0] != native[1]:
        raise ValueError("native placement changed")
    key["native"] = native[0]
    key["reference_engine"] = engine
    key["reference"] = runs[1]["runtime"]
    if runs[2]["runtime"] != key["reference"]:
        raise ValueError("reference settings changed")
    cases = [[(s["case"], s["length"]) for s in r["samples"]] for r in runs]
    if len(set(cases[0])) != len(cases[0]) or any(c != cases[0] for c in cases):
        raise ValueError("unpaired cases")
    tokens = [[s["ids"] for s in r["samples"]] for r in runs]
    if (tokens != tokens[::-1] or report["generated"] < 2 or
            any(len(ids) != report["generated"] for batch in tokens for ids in batch)):
        raise ValueError("unstable or incomplete generation")
    key["cases"] = cases[0]
    key["trajectories"] = tokens[:2]
    samples = [s for r in (runs[0], runs[3]) for s in r["samples"] if s["length"] == length]
    if not samples:
        raise ValueError("unmeasured prompt length")
    reference = [s for r in runs[1:3] for s in r["samples"] if s["length"] == length]
    first = median(positive(s["first_ms"]) for s in samples)
    remaining = median(positive(s["remaining_ms"]) for s in samples)
    differences = [case for (case, n), a, b in zip(cases[0], *tokens[:2], strict=True)
                   if n == length and a != b]
    return key, dict(prefill_rows=rows,
                     first_ms=first, different_cases_at_length=differences,
                     first_speedup=median(positive(s["first_ms"]) for s in reference)/first,
                     decode_speedup=median(positive(s["remaining_ms"]) for s in reference)/remaining,
                     decode_ids_per_s=(report["generated"]-1)*1000 / remaining,
                     peak_mib=max(positive(r["peak_mib"]) for r in (runs[0], runs[3])),
                     reference_peak_mib=max(positive(r["peak_mib"]) for r in runs[1:3]),
                     reference_differences=sum(a != b for a, b in zip(*tokens[:2], strict=True)))


def screen(reports, length, min_decode, max_mib, require_reference_gains=False):
    positive(min_decode)
    positive(max_mib)
    anchor = None
    choices = {}
    for report in reports:
        key, item = measure(report, length)
        if anchor is not None and anchor != key:
            raise ValueError("different workloads, policies or generated IDs")
        anchor = key
        rows = item["prefill_rows"]
        if rows in choices:
            raise ValueError("duplicate prefill candidate")
        choices[rows] = item
    feasible = [c for c in choices.values() if c["decode_ids_per_s"] >= min_decode and
                c["peak_mib"] <= min(max_mib, c["reference_peak_mib"])]
    if require_reference_gains:
        feasible = [c for c in feasible if c["first_speedup"] > 1 and c["decode_speedup"] > 1
                    and not c["reference_differences"]]
        if not feasible:
            return dict(prompt_tokens=length, min_decode=min_decode, max_mib=max_mib,
                        require_reference_gains=True, trial_prefill_rows=None, candidates=list(choices.values()))
    if not feasible:
        raise ValueError("no candidate meets decode and memory limits")
    best = min(feasible, key=lambda c: (c["first_ms"], c["peak_mib"], c["prefill_rows"]))
    return dict(prompt_tokens=length, min_decode=min_decode, max_mib=max_mib,
                require_reference_gains=require_reference_gains, trial_prefill_rows=best["prefill_rows"], candidates=list(choices.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--length", required=True, type=int)
    parser.add_argument("--min-decode", required=True, type=float)
    parser.add_argument("--max-mib", required=True, type=float)
    parser.add_argument("--require-reference-gains", action="store_true",
                        help="require faster first and remaining tokens at this length and exact IDs on all cases")
    args = parser.parse_args()
    reports = (json.loads(p.read_text()) for p in args.reports)
    result = screen(reports, args.length, args.min_decode, args.max_mib, args.require_reference_gains)
    print(json.dumps(result, indent=2))
    if result["trial_prefill_rows"] is None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
