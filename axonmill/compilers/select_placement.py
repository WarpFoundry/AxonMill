"""Screen host affinity on reversed single-stream SDK replays, without changing the host."""
import argparse
import json
from pathlib import Path
from statistics import median

from .select_batch import digest
from .select_prefill import positive

MODES = ("inherit", "pair", "compact")
LENGTHS = (16, 128, 512)


def measurements(report, modes):
    runs = report["runs"]
    if ([r["runtime"]["cpu_placement"] for r in runs] != list(modes+modes[::-1])
            or report["generated"] != 16 or report["capacity"] < 528
            or report["nvml_poll_ms"] != 10 or report["seed"] != 2901):
        raise ValueError("expected reversed SDK placement runs")
    for field in ("host_sha256", "sdk_sha256", "prompts_sha256", "tokenizer_sha256"):
        digest(report[field])
    identity = report["identity"]
    for field in ("manifest_sha256", "graph_sha256", "weights_sha256", "worker_sha256", "checkpoint_sha256"):
        digest(identity[field])
    launcher = runs[0]["runtime"]["launcher"]
    if len(launcher) < 2 or any(type(c) is not int or c < 0 for c in launcher) or launcher != sorted(set(launcher)):
        raise ValueError("invalid launcher mask")
    expected = [(i, LENGTHS[i%3]) for i in range(6, 30)]
    reference = [r["ids"] for r in runs[0]["samples"]]
    metrics = []
    for run in runs:
        config = run["runtime"]
        active = config["active"]
        width = {"pair": 2, "inherit": len(launcher), "compact": 1}[config["cpu_placement"]]
        if (run["engine"] != "muxrt" or config["launcher"] != launcher or len(active) != width
                or any(type(c) is not int for c in active) or active != sorted(set(active))
                or not set(active).issubset(launcher)):
            raise ValueError("inconsistent CPU placement")
        samples = run["samples"]
        if ([(s["case"], s["length"]) for s in samples] != expected or
                [s["ids"] for s in samples] != reference):
            raise ValueError("changed requests or generation")
        for row in samples:
            if len(row["ids"]) != 16 or any(type(t) is not int or t < 0 for t in row["ids"]):
                raise ValueError("invalid generation")
        panel = {}
        for length in LENGTHS:
            group = [s for s in samples if s["length"] == length]
            rest = [positive(s["remaining_ms"]) for s in group]
            panel[str(length)] = dict(first_ms=median(positive(s["first_ms"]) for s in group),
                                      decode_ids_per_s=15000/median(rest), worst_remaining_ms=max(rest))
        metrics.append(dict(**config, by_length=panel, peak_mib=positive(run["peak_mib"])))
    return metrics


def screen(report):
    metrics = measurements(report, MODES)
    identity = report["identity"]
    if any(row.get("stream_turns", 1) != 1 for row in metrics):
        raise ValueError("placement comparison requires single steps")
    eligible = {}
    for index, mode in enumerate(MODES[1:], 1):
        gains = []
        for order in (metrics, metrics[::-1]):
            base, candidate = order[0], order[index]
            for key, row in candidate["by_length"].items():
                old = base["by_length"][key]
                gains.append(row["decode_ids_per_s"]/old["decode_ids_per_s"]
                             if row["first_ms"] <= old["first_ms"]
                             and row["worst_remaining_ms"] <= old["worst_remaining_ms"]
                             and candidate["peak_mib"] <= base["peak_mib"] else 0)
        if min(gains) > 1:
            eligible[mode] = min(gains)
    return dict(placement=max(eligible, key=eligible.get, default="inherit"),
                minimum_decode_speedup=eligible, hardware=report["hardware"],
                sdk_sha256=report["sdk_sha256"], worker_sha256=identity["worker_sha256"],
                manifest_sha256=identity["manifest_sha256"], runs=metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    print(json.dumps(screen(json.loads(parser.parse_args().report.read_bytes())), indent=2))
