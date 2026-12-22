"""Reconcile paged attention binding traces with CUPTI kernel launches."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from .graph_profile import check_omission, grouped_queries, parse_activity


def audit(graph, replies, lines):
    if graph["prefix"]["page_rows"] != 16 or graph["prefix"]["fallback"] is not None:
        raise ValueError("expected incremental paged attention")
    nodes = {i for i, op in enumerate(graph["nodes"]) if op["op"] in ("causal_gqa", "causal_sdpa")}
    if not nodes or not replies:
        raise ValueError("no attention workload")
    counts = Counter()
    direct_limit = 0
    ids = {}
    turns = skipped = 0
    for row in replies:
        if row["id"] in ids:
            raise ValueError("duplicate request")
        ids[row["id"]] = row["ok"]["token_ids"]
        steps = row["trace"]
        generated = len(ids[row["id"]])
        prefill = len(steps)-generated+1
        if (generated < 1 or prefill < 1 or [step["phase"] for step in steps] !=
                ["prefill"]*prefill+["decode"]*(generated-1)):
            raise ValueError("incomplete generation trace")
        blocks = [step["resources"]["operators"][0]["rows"] for step in steps]
        if not blocks or any(type(n) is not int or n < 1 for n in blocks):
            raise ValueError("invalid attention block")
        turns += len(steps)
        end = 0
        for index, (step, rows) in enumerate(zip(steps, blocks, strict=True)):
            omit = graph["prefix"].get("skip_prompt_logits", False) and index < prefill-1
            check_omission(step["resources"]["operators"], graph["prefix"]["last_logits"] if omit else None)
            skipped += int(omit)
            if type(step["batch_width"]) is not int or not 1 <= step["batch_width"] <= 8:
                raise ValueError("invalid batch width")
            end += rows
            phase = step["phase"]
            if phase == "decode" and rows != 1:
                raise ValueError("invalid attention phase")
            ops = [op for op in step["resources"]["operators"] if op.get("node") in nodes]
            if sorted(op["node"] for op in ops) != sorted(nodes):
                raise ValueError("missing or duplicate attention node")
            for op in ops:
                if omit and op["node"] >= graph["prefix"].get("prompt_tail", len(graph["nodes"])):
                    if op.get("skipped_prompt_tail") is not True or op["rows"] != 0:
                        raise ValueError("expected omitted attention")
                    continue
                if op["rows"] != rows or op["rhs_pages"] != (end+15)//16:
                    raise ValueError("incorrect paged history")
                idx = op["node"]
                width = graph["nodes"][idx]["width"]
                grouped = grouped_queries(end-rows, rows, width)
                shared = "attention_tile_requests" in op
                if shared != ("attention_tail_requests" in op):
                    raise ValueError("incomplete tile and tail counters")
                for q, key, present in ((8, "attention_tile_requests", grouped > 0),
                                        (1, "attention_tail_requests", grouped < rows)):
                    size = op[key] if shared else int(present)
                    if (type(size) is not int or not 0 <= size <= step["batch_width"]
                            or bool(size) != present):
                        raise ValueError("invalid attention participation")
                    if size:
                        counts[phase, idx, shared, q, size] += 1
                        if not shared and q == 1 and width == 64 and end <= 128:
                            direct_limit += 1
    predicted, actual, phases = Counter(), Counter(), Counter()
    for (phase, idx, shared, q, size), count in counts.items():
        if count % size:
            raise ValueError("incomplete request group")
        predicted[shared, q] += count//size
        phases[phase] += count//size
    samples = clears = 0
    for _, _, name, params in parse_activity(lines):
        if name == "direct_attention":
            if params != "<64>" or not direct_limit:
                raise ValueError("incompatible short direct attention")
            direct_limit -= 1
            actual[False, 1] += 1
        if name in ("batch_attention", "causal_attention"):
            q = int(params.strip("<>").split(",")[0])
            actual[name == "batch_attention", q] += 1
        if name == "argmax_token":
            samples += 1
        if name == "clear_feedback":
            clears += 1
    if actual != predicted or samples != turns-skipped or clears != skipped:
        raise ValueError("activity does not match worker bindings")
    return dict(output_sha256=hashlib.sha256(json.dumps(ids, sort_keys=True).encode()).hexdigest(),
                launches=sum(actual.values()), by_phase=dict(phases),
                unbatched_launches=sum(counts.values()), requests=len(ids), turns=turns)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("deployment", "trace", "events"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.deployment/"package/muxrt_model.json").read_bytes())
    graph = manifest["targets"]["cuda"]["worker_options"]["graph"]
    with args.trace.open() as trace, args.events.open() as events:
        print(json.dumps(audit(graph, list(map(json.loads, trace)), events)))
