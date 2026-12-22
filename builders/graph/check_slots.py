"""Compare production generation and complete diagnostic rows across prefix layouts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def run(host, folder, sdk, trace, cases, cache):
    env = dict(os.environ, MUXRT_CACHE=cache, MUXRT_POLICY="round-robin")
    env.pop("PYTHONPATH", None)
    env.pop("MUXRT_MEASURE_WORKER_STEPS", None)
    if trace:
        env["MUXRT_MEASURE_WORKER_STEPS"] = "1"
    deploy = folder/"deploy.json"
    command = [host, "run", deploy]
    if sdk:
        command = [host, "stream", deploy, "--reuse"]
    jobs = [dict(id=str(i), model="graph", task="forward", trace=trace,
                 input=dict(token_ids=list(range(1, length+1)), max_new_tokens=count,
                            prefill_rows=block, trace_logits=trace))
            for i, (length, count, block) in enumerate(cases)]
    output = subprocess.check_output(command, env=env, timeout=180, text=True,
                                     input="".join(json.dumps(job)+"\n" for job in jobs))
    replies = list(map(json.loads, output.splitlines()))
    if not sdk:
        replies.sort(key=lambda row: int(row["id"]))
    ids, scores = [], []
    for row, (length, count, _) in zip(replies, cases, strict=True):
        assert len(row["ok"]["token_ids"]) == count
        ids.append(row["ok"]["token_ids"])
        if trace:
            logits = [op for step in row["trace"] for op in step["resources"]["operators"] if "logits" in op]
            assert [op["position"] for op in logits] == list(range(length+count-1))
            scores.extend(op["logits"] for op in logits)
    return ids, np.asarray(scores, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    rows = []
    for folder in args.folders:
        manifest = json.loads((folder/"package/muxrt_model.json").read_bytes())
        target = manifest["targets"]["cuda"]
        graph = target["worker_options"]["graph"]
        mapping = json.loads((folder/"mapping.json").read_bytes())
        capacity, vocab = graph["nodes"][-1]["shape"]
        block = graph["prefix"]["prefill_rows"]
        worker = hashlib.sha256((folder/"package/worker").read_bytes()).hexdigest()
        identity = worker, capacity, vocab, block
        cases = [(1, 3, 1), (15, 4, 7), (16, 4, 16), (17, 4, block), (capacity-4, 4, block)]
        with tempfile.TemporaryDirectory() as cache:
            ids, _ = run(args.host, folder, False, False, cases, cache)
            direct, _ = run(args.host, folder, True, False, cases, cache)
            traced, scores = run(args.host, folder, False, True, [(17, 3, block)], cache)
        assert direct == ids and scores.shape == (19, vocab) and np.isfinite(scores).all()
        if not rows:
            reference = ids, traced, scores
            baseline = target, mapping, identity
        assert identity == baseline[2] and ids == reference[0] and traced == reference[1]
        assert np.array_equal(scores, reference[2]), float(np.max(np.abs(scores-reference[2])))
        assert target["state_spec"] == baseline[0]["state_spec"]
        assert target["execution_plan"] == baseline[0]["execution_plan"]
        assert mapping["weights_sha256"] == baseline[1]["weights_sha256"]
        rows.append(dict(deployment=folder.name, max_sessions=target["max_sessions"],
                         session_mib=target["session_mib"]["$device"],
                         workspace_bytes=mapping["workspace_bytes"], scratch_bytes=sum(mapping["scratch_slots"]),
                         prefill_rows=block, diagnostic_rows=graph["prefix"].get("diagnostic_rows", block),
                         changed_logits=int(np.count_nonzero(scores != reference[2])),
                         max_abs=float(np.max(np.abs(scores-reference[2])))))
    print(json.dumps(dict(cases=cases, token_ids=ids, diagnostic_ids=traced, diagnostic_shape=list(scores.shape),
                          weights_sha256=mapping["weights_sha256"],
                          worker_sha256=worker,
                          results=rows), indent=2))


if __name__ == "__main__":
    main()
