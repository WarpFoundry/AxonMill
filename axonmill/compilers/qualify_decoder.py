"""Screen one BF16 deployment against paired choice and single-stream ABBA evidence."""
import argparse
import gzip
import json
from pathlib import Path
import re
from statistics import median

from .placement import check_placement
from .choice_quality import native_pair, reference_engine, score, validate
from .select_prefill import measure
from .select_regions import read_report, stream_profile

LENGTHS = (16, 128, 512)


def check_binding(labels, quality, perf):
    validate(labels, quality)
    identity = perf["identity"]
    if (quality["identities"][native_pair(quality)[1]] != identity or not perf["hardware"] or
            any(quality[k] != perf[k] for k in ("hardware", "capacity", "host_sha256",
                                                "sdk_sha256", "tokenizer_sha256"))):
        raise ValueError("different deployment or environment")
    hashes = [perf[k+"_sha256"] for k in ("host", "sdk", "tokenizer", "prompts")]
    # Legacy evidence can still be replayed, but a new capture must bind
    # the physical plan and device together in both timing and quality.
    if ("device_sha256" in perf or "device_sha256" in quality
            or any("plan_sha256" in item for item in quality["identities"].values())):
        if perf.get("device_sha256") != quality.get("device_sha256"):
            raise ValueError("different measured devices")
        hashes.append(perf.get("device_sha256"))
        hashes.extend(item.get("plan_sha256") for item in quality["identities"].values())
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
    engine = reference_engine(quality)
    if engine != reference_engine(perf):
        raise ValueError("different quality and timing references")
    if (not ref["version"] or cfg["block_size"] != 16 or cfg["eager"] is not False
            or (engine == "vllm" and (cfg["blocks"]*16 < perf["capacity"]
                                      or not {1, *LENGTHS}.issubset(cfg["capture_sizes"])))):
        raise ValueError("unexpected reference policy")
    placements = quality.get("placements", {})
    native = [placements.get(name) for name in native_pair(quality)]
    native.extend(run.get("runtime") for run in perf["runs"] if run["engine"] == "muxrt")
    profiled = any("direct_stream" in item for item in quality["identities"].values())
    if profiled or any(x is not None for x in native):
        physical = profiled or any(isinstance(state, dict) and "topology" in state for state in native)
        for state in native:
            check_placement(state, physical=physical)
        if (len({x["cpu_placement"] for x in native}) != 1
                or any(x["launcher"] != native[0]["launcher"] for x in native)):
            raise ValueError("different SDK placement policies")
        if profiled:
            actual = stream_profile(native[0].get("stream_turns", 1), native[0]["cpu_placement"])
            if any(json.dumps(item.get("direct_stream"), sort_keys=True) != json.dumps(actual, sort_keys=True)
                   for item in quality["identities"].values()):
                raise ValueError("different deployed and measured stream settings")
        turns = [x.get("stream_turns", 1) for x in native]
        if any(type(n) is not int or not 1 <= n <= 16 or n != turns[0] for n in turns):
            raise ValueError("different or invalid stream turns")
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
    engine = reference_engine(quality)
    result = score(labels, quality["answers"], names, engine)
    parity = "frontend_ids_equal" if names[0] == "onnx" else "fusion_ids_equal"
    failures = [k for k in (parity, "no_score_drop_vs_"+engine) if not result[k]]
    if names[0] == "onnx" and result["changes_from"][engine]["lost"]:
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
        item["by_order"] = {"muxrt_first": order_metrics(a, b, length),
                            engine+"_first": order_metrics(d, c, length)}
        metrics[str(length)] = item
        for name in ("first_speedup", "decode_speedup"):
            if item[name] < 1.0 or any(pair[name] < 1.0 for pair in item["by_order"].values()):
                failures.append(f"{name}@{length}")
    return dict(policy="decoder-frontends-v1" if names[0] == "onnx" else "decoder-parity-v2", manifest_sha256=perf["identity"]["manifest_sha256"], quality=result,
                by_prompt_tokens=metrics, failures=failures, passed=not failures)


def first_difference(streams):
    prefix = []
    for values in zip(*streams.values(), strict=True):
        if len(set(values)) > 1:
            return dict(prefix=prefix, step=len(prefix), tokens=dict(zip(streams, values)))
        prefix.append(values[0])


def divergence(labels, quality, perf):
    """Locate mismatches in one validated pair, stopping at its own common history."""
    engine = reference_engine(quality)
    answers = quality["answers"]
    choices, generations = [], []
    for i, row in enumerate(labels["rows"]):
        tokens = {key: answers[key][i] for key in ("onnx", "pt2", engine)}
        if len(set(tokens.values())) > 1:
            gold = labels["letters"][row["answer"]]
            lost = [name for name in ("onnx", "pt2") if tokens[name] != gold == tokens[engine]]
            choices.append(dict(index=i, id=row["id"], gold=gold, tokens=tokens, lost=lost))
    native, peer = perf["runs"][:2]
    for left, right in zip(native["samples"], peer["samples"], strict=True):
        diff = first_difference({"muxrt": left["ids"], engine: right["ids"]})
        if diff:
            step = diff["step"]
            generations.append(dict(case=left["case"], length=left["length"],
                                    phase="decode" if step else "prefill",
                                    consumed=left["length"] + step, **diff))
    return dict(choices=choices, generations=generations)


def qualify_both(labels, quality, perf, second_quality, second_perf):
    """Require both peers on the same dual-export deployment and workload."""
    results = {}
    binding = None
    for answers, timings in ((quality, perf), (second_quality, second_perf)):
        engine = reference_engine(answers)
        if engine in results or native_pair(answers) != ("onnx", "pt2"):
            raise ValueError("expected both references with dual frontend evidence")
        results[engine] = qualify(labels, answers, timings)
        key, _ = measure(timings, LENGTHS[0])
        native = {k: v for k, v in key.items() if k not in ("reference", "reference_engine", "trajectories")}
        current = (native, key["trajectories"][0], answers["identities"], answers["sources"],
                   answers["mappings"], answers.get("placements"), answers["answers"]["onnx"],
                   answers["answers"]["pt2"])
        if binding is not None and binding != current:
            raise ValueError("native deployment, outputs or workload changed across references")
        binding = current
    return dict(policy="decoder-two-references-v1", references=results,
                passed=all(item["passed"] for item in results.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("labels", "answers", "abba"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--second", nargs=2, type=Path, metavar=("ANSWERS", "ABBA"),
                        help="require vLLM and SGLang on an identical dual-export deployment")
    parser.add_argument("--require-pass", action="store_true")
    args = parser.parse_args()
    try:
        with gzip.open(args.labels, "rt") as f:
            labels = json.load(f)
        reports = [json.loads(read_report(p)) for p in (args.answers, args.abba, *(args.second or []))]
        result = (qualify_both if args.second else qualify)(labels, *reports)
    except (KeyError, ValueError, TypeError, OSError, IndexError) as exc:
        parser.error(f"invalid evidence: {exc}")
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.require_pass and not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
