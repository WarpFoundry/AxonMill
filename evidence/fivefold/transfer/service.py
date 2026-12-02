"""Time admitted requests across the MuxRT service socket on frozen transfer inputs."""

import argparse
import json
import math
import statistics
import subprocess
import uuid
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

from axonmill.measure import endpoints, exchange
from axonmill.source import digest


def measure(
    binary,
    worker,
    cache,
    package,
    work,
    output,
    outside,
    driver=None,
    quality_reference=None,
    score=False,
):
    panels = json.loads((work / "inputs.json").read_text())["speed"]
    name = json.loads((package / "muxrt_model.json").read_text())["model"]
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    result = {
        "model": name,
        "binary": str(binary.resolve()),
        "binary_sha256": digest(binary),
        "manifest_sha256": digest(package / "muxrt_model.json"),
        "inputs_sha256": digest(work / "inputs.json"),
        "cases": {},
    }
    with ExitStack() as resources:
        sock = resources.enter_context(
            endpoints(
                binary, [package], worker.resolve(), cache, output, outside, native=True
            )
        )
        if driver:
            proc = resources.enter_context(
                subprocess.Popen(
                    [str(driver), str(sock)],
                    text=True,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                )
            )
            resources.callback(proc.stdin.close)
            result["sdk_sha256"] = digest(driver)

        def submit(req):
            if driver:
                proc.stdin.write(json.dumps(req) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"SDK driver exited: {proc.poll()}")
                msg = json.loads(line)
                return msg["reply"]["ok"], msg["client_s"], msg["writes"]
            start = perf_counter()
            reply = exchange(sock, req)
            return reply["ok"], perf_counter() - start, None

        result["service_start_and_admission_s"] = perf_counter() - started
        snapshot = exchange(sock, {"instances": True})
        (output / "ready.json").write_text(json.dumps(snapshot, indent=2))
        for bucket, rows in panels.items():
            for batch in (1, 4):
                groups = [rows[i : i + batch] for i in range(0, len(rows), batch)]
                trials = []
                for iteration in range(4):
                    for group in groups[:1] if iteration == 0 else groups:
                        req = {
                            "id": uuid.uuid4().hex,
                            "model": name,
                            "task": "rsi-generate",
                            "input": {
                                "input_ids": [row["input_ids"] for row in group],
                                "output_tokens": 9,
                            },
                        }
                        v, elapsed, writes = submit(req)
                        lengths = [len(row["input_ids"]) for row in group]
                        if (
                            v["input_tokens"] != lengths
                            or v["cached_input_tokens"] != [0] * batch
                            or v["output_tokens"] != [9] * batch
                            or any(len(t) != 9 for t in v["token_ids"])
                        ):
                            raise ValueError(
                                "served batch disagrees with the frozen request"
                            )
                        if iteration:
                            trials.append(
                                {
                                    "pass_id": iteration,
                                    "ids": [row["id"] for row in group],
                                    "input_tokens": sum(lengths),
                                    "token_ids": v["token_ids"],
                                    "client_s": elapsed,
                                    "writes": writes,
                                    "prefill_s": v["prefill_s"],
                                    "decode_s": v["decode_s"],
                                }
                            )
                total = sum(r["client_s"] for r in trials)
                prefill = sum(r["prefill_s"] for r in trials)
                decode = sum(r["decode_s"] for r in trials)
                lat = sorted(1000 * r["client_s"] for r in trials)
                case = {
                    "requests": len(trials),
                    "client_s": total,
                    "worker_prefill_tok_s": sum(r["input_tokens"] for r in trials)
                    / prefill,
                    "worker_decode_tok_s": len(trials) * batch * 8 / decode,
                    "client_output_tok_s": len(trials) * batch * 9 / total,
                    "client_p50_ms": statistics.median(lat),
                    "client_p95_ms": lat[math.ceil(0.95 * len(lat)) - 1],
                    "mean_outside_worker_timers_ms": 1000
                    * (total - prefill - decode)
                    / len(trials),
                }
                result["cases"][f"{bucket}/b{batch}"] = {**case, "trials": trials}
                print(name, bucket, batch, case, flush=True)
        if score:
            banks = json.loads((work / "inputs.json").read_text())["banks"]
            refs = (
                json.loads(quality_reference.read_text()) if quality_reference else {}
            )
            observations = {}
            reference_rows = {}
            for bank in ("eval-flat", "eval-agent"):
                rows = [
                    row for row in banks[bank] if 32 <= len(row["input_ids"]) <= 768
                ][:8]
                items = []
                for row in rows:
                    ids = row["input_ids"]
                    key = bank + "/" + row["id"]
                    data = {
                        "input_ids": ids,
                        "logits_span": [len(ids) - 17, len(ids) - 1],
                        "k": 128,
                    }
                    if quality_reference:
                        data["token_ids_by_position"] = [t["ids"] for t in refs[key]]
                    v, elapsed, writes = submit(
                        {
                            "id": uuid.uuid4().hex,
                            "task": "rsi-score",
                            "model": name,
                            "input": data,
                        }
                    )
                    if len(v["rows"]) != 16:
                        raise ValueError("incomplete score")
                    teacher = refs[key] if quality_reference else v["rows"]
                    values = []
                    for t, c in zip(teacher, v["rows"], strict=True):
                        if t["ids"] != c["ids"]:
                            raise ValueError("score support changed")
                        lp = t["logp"] + [t["tail_logp"]]
                        lq = c["logp"] + [c["tail_logp"]]
                        values.append(
                            sum(
                                math.exp(x) * (x - y)
                                for x, y in zip(lp, lq, strict=True)
                            )
                        )
                    items.append(
                        {
                            "id": row["id"],
                            "positions": len(values),
                            "kl": statistics.mean(values),
                            "matches": sum(
                                t["argmax"] == c["argmax"]
                                for t, c in zip(teacher, v["rows"], strict=True)
                            ),
                            "client_s": elapsed,
                            "writes": writes,
                        }
                    )
                    if not quality_reference:
                        reference_rows[key] = v["rows"]
                observations[bank] = items
            result["top128_tail_score"] = observations
            if not quality_reference:
                (output / "support.json").write_text(json.dumps(reference_rows))
    (output / "receipt.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("binary", "worker", "cache", "package", "work", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--outside", type=int, default=1536)
    p.add_argument("--driver", type=Path)
    p.add_argument("--quality-reference", type=Path)
    p.add_argument("--score", action="store_true")
    measure(**vars(p.parse_args()))
