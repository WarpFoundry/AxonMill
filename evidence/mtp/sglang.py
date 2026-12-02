"""Record resident SGLang greedy calls for the RSI speculative benchmark."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns
import urllib.request


def generate(url, input_ids, cap):
    payload = {"input_ids": input_ids, "sampling_params": {
        "temperature": 0, "max_new_tokens": cap, "ignore_eos": True}}
    request = urllib.request.Request(url.rstrip("/") + "/generate",
                                     json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
    start = perf_counter_ns()
    with urllib.request.urlopen(request, timeout=180) as stream:
        response = json.load(stream)
    elapsed = (perf_counter_ns() - start) / 1e9
    meta = response["meta_info"]
    tokens = response["output_ids"]
    if len(tokens) != cap or meta["prompt_tokens"] != len(input_ids):
        raise ValueError("unexpected input or output length")
    result = dict(token_ids=[tokens], elapsed_s=elapsed)
    if "spec_accept_token_num" in meta:
        # The last verification can compute tokens past the hard output cap.
        # Each earlier round emits draft matches plus one target token.
        # If the last round is truncated its committed prefix can be all draft.
        accepted = min(meta["spec_accept_token_num"], cap - meta["spec_verify_ct"])
        result.update(sglang_accepted_tokens=meta["spec_accept_token_num"],
                      accepted_tokens=accepted,
                      proposed_tokens=meta["spec_draft_token_num"],
                      verification_steps=meta["spec_verify_ct"], verification_tokens=cap - 1)
        # SGLang's numerator includes the prefill token; preserve its own metric.
        result["sglang_accept_length"] = meta["spec_accept_length"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("panel", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--warm-panel", action="store_true")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.panel.read_text().splitlines()]
    for row in rows if args.warm_panel else rows[:1]:
        generate(args.url, row["input_ids"][0], args.tokens)
    with args.output.open("x") as stream:
        for repeat in range(args.repeats):
            for row in rows:
                ids, = row["input_ids"]
                result = generate(args.url, ids, args.tokens)
                stream.write(json.dumps(dict(**row, repeat=repeat, **result)) + "\n")
                stream.flush()


if __name__ == "__main__":
    main()
