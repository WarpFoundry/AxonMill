"""Pair stock Transformers prompt lookup with a resident MuxRT package."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
import uuid

from target import generate, model_from
from package import stage


def record(args, client):
    rows = [json.loads(line) for line in args.panel.read_text().splitlines()]
    if any(len(row["input_ids"]) != 1 or len(row["input_ids"][0]) + args.tokens > args.context for row in rows):
        raise ValueError("input exceeds declared batch or context")
    for row in rows if args.warmups is None else rows[:args.warmups]:
        client(row["input_ids"][0])
    with (args.output / "trials.jsonl").open("x") as out:
        for repeat in range(args.repeats):
            for row in rows:
                start = perf_counter()
                result = client(row["input_ids"][0])
                elapsed = perf_counter() - start
                tokens = result.pop("token_ids")
                if len(tokens) < args.tokens:
                    raise ValueError("generation stopped before the fixed budget")
                if len(tokens) > args.tokens:
                    result["overflow_ids"] = tokens[args.tokens:]
                trial = dict(**row, repeat=repeat, elapsed_s=elapsed, returned_tokens=len(tokens),
                             token_ids=[tokens[:args.tokens]], **result)
                print(json.dumps(trial), file=out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("ar", "official", "muxrt", "muxrt-ar"))
    for name in ("target", "output", "panel", "muxrt-root", "binary", "worker-python", "cache"):
        parser.add_argument("--" + name, type=Path, required=name in ("target", "output", "panel"))
    for name, default in (("width", 4), ("ngram", 2), ("context", 1024), ("tokens", 64),
                          ("repeats", 8), ("grant", 12288), ("rounds", 4), ("graph-capacity", 0)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--assistant-graph-capacity", type=int, default=0)
    parser.add_argument("--assistant", type=Path, help="compare an independent checkpoint via stock assisted generation")
    parser.add_argument("--natural-width", action="store_true")
    parser.add_argument("--warmups", type=int, help="number of prompts warmed per arm (all by default)")
    args = parser.parse_args()
    if args.warmups is not None and args.warmups < 1:
        parser.error("warmups must be positive")
    if args.arm.startswith("muxrt") and not all((args.muxrt_root, args.binary, args.worker_python, args.cache)):
        parser.error("MuxRT arms require --muxrt-root, --binary, --worker-python and --cache")
    args.output.mkdir(parents=True)
    workload = dict(arm=args.arm, panel_sha256=hashlib.sha256(args.panel.read_bytes()).hexdigest(),
                    context=args.context, warmups=args.warmups, graph_capacity=args.graph_capacity,
                    natural_width=args.natural_width, width=args.width, max_ngram=args.ngram,
                    output_tokens=args.tokens, repeats=args.repeats, target=args.target.name)
    workload["assistant_graph_capacity"] = args.assistant_graph_capacity
    workload["assistant"] = args.assistant.name if args.assistant else None
    (args.output / "workload.json").write_text(json.dumps(workload, indent=2) + "\n")
    if args.arm in ("ar", "official"):
        model = model_from(args.target)
        options = {}
        if args.arm == "official" and args.assistant:
            assistant = model_from(args.assistant)
            assistant.generation_config.num_assistant_tokens = args.width
            assistant.generation_config.num_assistant_tokens_schedule = "constant"
            assistant.generation_config.assistant_confidence_threshold = 0.0
            assistant.generation_config.eos_token_id = None
            options["assistant_model"] = assistant
        elif args.arm == "official":
            options.update(prompt_lookup_num_tokens=args.width, max_matching_ngram_size=args.ngram)
        record(args, lambda ids: dict(token_ids=generate(model, ids, args.tokens, options)))
        return

    from axonmill.measure import endpoints, exchange
    package = stage(args, args.output / "package")
    profile = ("assisted" if args.assistant else "lookup") if args.arm == "muxrt" else "ar"
    with endpoints(args.binary, [package], args.worker_python, args.cache, args.output, 1024,
                   native=True, profile=profile) as sock:
        def client(ids):
            request = dict(id=uuid.uuid4().hex, task="spec-generate", model=args.target.name,
                           input=dict(input_ids=ids, max_new_tokens=args.tokens, stop_ids=[]))
            return exchange(sock, request)["ok"]

        record(args, client)


if __name__ == "__main__":
    main()
