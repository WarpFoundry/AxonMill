"""Screen one BF16 deployment against paired choice and single-stream ABBA evidence."""
import argparse
import gzip
import json
from pathlib import Path
import re
from statistics import median

from .choice_quality import native_pair, score, validate
from .select_prefill import measure

LENGTHS = (16, 128, 512)


def check_binding(labels, quality, perf):
    validate(labels, quality)
    identity = perf["identity"]
    if (quality["identities"][native_pair(quality)[1]] != identity or not perf["hardware"] or
            any(quality[k] != perf[k] for k in ("hardware", "capacity", "host_sha256",
                                                "sdk_sha256", "tokenizer_sha256"))):
        raise ValueError("different deployment or environment")
    hashes = [perf[k+"_sha256"] for k in ("host", "sdk", "tokenizer", "prompts")]
    hashes.append(quality["panel_sha256"])
    for package in quality["identities"].values():
        hashes.extend(package[k+"_sha256"] for k in ("checkpoint", "config", "worker", "weights",
                                                    "graph", "manifest", "graph_without_prefill_rows"))
    if any(not isinstance(h, str) or not re.fullmatch("[0-9a-f]{64}", h) for h in hashes):
        raise ValueError("missing or invalid digest")
    if (perf["capacity"] < max(LENGTHS)+16 or perf["generated"] != 16 or
            perf["nvml_poll_ms"] != 10 or perf["seed"] != 2901):
        raise ValueError("different workload")
    ref = quality["reference"]
    cfg = ref["runtime"]
    if (not ref["version"] or cfg["block_size"] != 16 or cfg["blocks"]*16 < perf["capacity"]
            or cfg["eager"] is not False or not {1, *LENGTHS}.issubset(cfg["capture_sizes"])):
        raise ValueError("unexpected reference policy")
    placements = quality.get("placements", {})
    native = [placements.get(name) for name in native_pair(quality)]
    native.extend(run.get("runtime") for run in perf["runs"] if run["engine"] == "muxrt")
    if any(x is not None for x in native):
        if (not all(native) or len({x["cpu_placement"] for x in native}) != 1
                or any(x["launcher"] != native[0]["launcher"] for x in native)):
            raise ValueError("different SDK placement policies")
    expected = dict(ref, runtime=dict(cfg, max_tokens=16))
    if len(perf["runs"]) != 4 or perf["runs"][1]["runtime"] != expected:
        raise ValueError("different reference settings")


def order_metrics(native, reference, length):
    def timing(run, field):
        return median(s[field] for s in run["samples"] if s["length"] == length)

    result = {}
    for phase, field in (("first", "first_ms"), ("decode", "remaining_ms")):
        result[phase+"_ms"] = timing(native, field)
        result["reference_"+phase+"_ms"] = timing(reference, field)
        result[phase+"_speedup"] = result["reference_"+phase+"_ms"] / result[phase+"_ms"]
    return result


def qualify(labels, quality, perf):
    check_binding(labels, quality, perf)
    names = native_pair(quality)
    result = score(labels, quality["answers"], names)
    parity = "frontend_ids_equal" if names[0] == "onnx" else "fusion_ids_equal"
    failures = [k for k in (parity, "no_score_drop_vs_vllm") if not result[k]]
    if names[0] == "onnx" and result["changes_from"]["vllm"]["lost"]:
        failures.append("lost_reference_answers")
    metrics = {}
    for length in LENGTHS:
        key, item = measure(perf, length)
        if length == LENGTHS[0]:
            if key["cases"] != [(i, LENGTHS[i % 3]) for i in range(6, 30)]:
                raise ValueError("incomplete or reordered ABBA panel")
            if any(type(t) is not int or t < 0 for batch in key["trajectories"] for ids in batch for t in ids):
                raise ValueError("invalid generated token")
            if item["peak_mib"] > item["reference_peak_mib"]:
                failures.append("peak_mib")
        # measure has already validated the ABBA order, paired cases and raw times.
        a, b, c, d = perf["runs"]
        item["by_order"] = dict(muxrt_first=order_metrics(a, b, length),
                                vllm_first=order_metrics(d, c, length))
        metrics[str(length)] = item
        for name in ("first_speedup", "decode_speedup"):
            if item[name] < 1.0 or any(pair[name] < 1.0 for pair in item["by_order"].values()):
                failures.append(f"{name}@{length}")
    return dict(policy="decoder-frontends-v1" if names[0] == "onnx" else "decoder-parity-v2", manifest_sha256=perf["identity"]["manifest_sha256"], quality=result,
                by_prompt_tokens=metrics, failures=failures, passed=not failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("labels", "answers", "abba"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--require-pass", action="store_true")
    args = parser.parse_args()
    try:
        with gzip.open(args.labels, "rt") as f:
            labels = json.load(f)
        result = qualify(labels, json.loads(args.answers.read_bytes()), json.loads(args.abba.read_bytes()))
    except (KeyError, ValueError, TypeError, OSError, IndexError) as exc:
        parser.error(f"invalid evidence: {exc}")
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.require_pass and not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
