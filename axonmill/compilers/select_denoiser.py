"""Select a measured denoising plan at fixed batch width and admission limit."""
import argparse
import json
from pathlib import Path

from .select_batch import DENOISER_MIN_SPEEDUP, digest, paired_scores


def verify_states(report, proof, width):
    for key in ("weights_sha256", "hardware", "host_sha256"):
        if proof[key] != report[key]:
            raise ValueError("latent replay belongs to a different deployment")
    digest(proof["rgb_sha256"])
    steps = proof["steps"]
    if (not isinstance(steps, list) or len(steps) < max(2, width)
            or any(type(n) is not int or not 1 <= n <= 50 for n in steps)
            or len(set(steps)) < 2 or len(proof["states"]) != len(steps)):
        raise ValueError("expected mixed-length latent replay")
    for n, hashes in zip(steps, proof["states"], strict=True):
        if not isinstance(hashes, list) or len(hashes) != n:
            raise ValueError("incomplete iteration state sequence")
        for value in hashes:
            digest(value)
    verified = set()
    probes = set()
    serial = set()
    for w, item in zip(proof["widths"], proof["deployments"], strict=True):
        if type(w) is not int or not 1 <= w <= 8:
            raise ValueError("invalid latent replay width")
        graph = digest(item["graph_sha256"])
        if item["worker_sha256"] != report["worker_sha256"] or graph not in report["plans_sha256"]:
            continue
        probe = digest(item["probe_sha256"])
        if w == 1:
            serial.add(probe)
        if w == width:
            verified.add(graph)
            probes.add(probe)
    if (len(probes) != 1 or not probes.issubset(serial)
            or verified != set(report["plans_sha256"])):
        raise ValueError("missing matched plan state evidence")


def select(report, proof, budget):
    if report["task"] != "diffuse-plan-comparison":
        raise ValueError("expected a paired denoising plan comparison")
    width, other = report["widths"]
    sessions = report["max_sessions"]
    memory = report["session_mib"]
    if (any(type(x) is not int for x in (width, other, sessions, budget))
            or width != other or not 1 <= width <= min(8, sessions) or sessions > 64
            or budget < 1 or len(memory) != 2 or any(type(m) is not int or m < 1 for m in memory)):
        raise ValueError("invalid batch or session limits")
    if not isinstance(report["hardware"], str) or not report["hardware"].strip():
        raise ValueError("missing hardware")
    for key in ("logical_sha256", "weights_sha256", "host_sha256", "worker_sha256", "diagnostic_sha256"):
        digest(report[key])
    plans = [digest(h) for h in report["plans_sha256"]]
    if len(plans) != 2 or plans[0] == plans[1]:
        raise ValueError("expected two distinct plans")
    for _, trace in zip(plans, report["shared_requests"], strict=True):
        seen = trace["denoise"]
        if type(seen) is not int or not (seen == 0 if width == 1 else 2 <= seen <= width):
            raise ValueError("invalid observed width")
    verify_states(report, proof, width)
    scores = paired_scores(report["trials"], 2, True)
    best = int(scores[1] >= DENOISER_MIN_SPEEDUP and memory[1]*sessions <= budget)
    total = memory[best]*sessions
    if total > budget:
        raise ValueError("no qualified plan within budget")
    return dict(schema="denoiser-plan-v1", batch_size=width, max_sessions=sessions,
                max_session_mib=budget, total_session_mib=total, graph_sha256=plans[best],
                hardware=report["hardware"], worker_sha256=report["worker_sha256"],
                weights_sha256=report["weights_sha256"], host_sha256=report["host_sha256"],
                worst_median_speedup=scores[best], selected="candidate" if best else "control")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("states", type=Path)
    parser.add_argument("--max-session-mib", type=int, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(select(json.loads(args.report.read_bytes()), json.loads(args.states.read_bytes()),
                                args.max_session_mib), indent=2, allow_nan=False))
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))
