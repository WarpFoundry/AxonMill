"""Record resident SGLang greedy calls for the RSI speculative benchmark."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns
import urllib.request
import uuid


def streamed_output(stream):
    first = end = None
    response = None
    total = 0
    for line in stream:
        if not line.startswith(b"data:"):
            continue
        body = line[5:].strip()
        if body == b"[DONE]":
            break
        data = json.loads(body)
        if "error" in data:
            raise RuntimeError(data["error"])
        progress = data["meta_info"]["completion_tokens"]
        if first is None and progress:
            if progress != 1:
                raise ValueError(f"first SSE chunk already contains {progress} tokens")
            first = perf_counter_ns()
        if progress < total:
            raise ValueError("SSE token count went backwards")
        if progress > total:
            end = perf_counter_ns()
            total = progress
        response = data
    if response is None or first is None or total < 1 or len(response["output_ids"]) != total:
        raise ValueError("incomplete cumulative token stream")
    return response, dict(decode_tokens=total-1, decode_elapsed_s=(end-first)/1e9 if total > 1 else 0)


def generate(url, input_ids, cap, isolate_prefixes=False, measure_decode=False, stop_ids=()):
    payload = {"input_ids": input_ids, "sampling_params": {
        "temperature": 0, "max_new_tokens": cap, "ignore_eos": True}}
    if stop_ids:
        payload["sampling_params"].update(ignore_eos=False, stop_token_ids=list(stop_ids), no_stop_trim=True)
    if measure_decode:
        payload["stream"] = True
    if isolate_prefixes:
        payload["extra_key"] = uuid.uuid4().hex
    request = urllib.request.Request(url.rstrip("/") + "/generate",
                                     json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
    start = perf_counter_ns()
    with urllib.request.urlopen(request, timeout=180) as stream:
        if measure_decode:
            response, decode = streamed_output(stream)
        else:
            response, decode = json.load(stream), {}
    elapsed = (perf_counter_ns() - start) / 1e9
    meta = response["meta_info"]
    tokens = response["output_ids"]
    valid_length = len(tokens) == cap or (0 < len(tokens) < cap and tokens[-1] in stop_ids)
    if not valid_length or meta["prompt_tokens"] != len(input_ids):
        raise ValueError("unexpected input or output length")
    result = dict(token_ids=[tokens], elapsed_s=elapsed, **decode)
    if isolate_prefixes:
        if meta.get("cached_tokens") != 0:
            raise ValueError(f"cold-prefix benchmark requires reported zero cached tokens: {meta.get('cached_tokens')}")
        result["cached_tokens"] = 0
    accepted_key = "spec_num_correct_drafts" if "spec_num_correct_drafts" in meta else "spec_accept_token_num"
    proposed_key = "spec_num_proposed_drafts" if "spec_num_proposed_drafts" in meta else "spec_draft_token_num"
    if accepted_key in meta:
        # The last verification can compute tokens past the hard output cap.
        # Each earlier round emits draft matches plus one target token.
        # If the last round is truncated its committed prefix can be all draft.
        accepted = max(0, min(meta[accepted_key], len(tokens) - meta["spec_verify_ct"]))
        result.update(sglang_accepted_tokens=meta[accepted_key],
                      accepted_tokens=accepted,
                      proposed_tokens=meta[proposed_key],
                      verification_steps=meta["spec_verify_ct"], verification_tokens=len(tokens) - 1)
        # SGLang's numerator includes the prefill token; preserve its own metric.
        result["sglang_accept_length"] = meta["spec_accept_length"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("panel", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--measure-decode", action="store_true", help="time from the first streamed token to the last")
    parser.add_argument("--stop-id", type=int, action="append", default=[],
                        help="honor the model's EOS and retain the stopping token in the output")
    parser.add_argument("--warmup", type=int, default=1, help="number of initial prompts to warm")
    parser.add_argument("--warm-panel", action="store_true")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--isolate-prefixes", action="store_true",
                        help="use a new cache namespace and verify zero prefix reuse for each request")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.panel.read_text().splitlines()]
    for row in rows if args.warm_panel else rows[:args.warmup]:
        generate(args.url, row["input_ids"][0], args.tokens, args.isolate_prefixes, args.measure_decode, args.stop_id)
    with args.output.open("x") as stream:
        for repeat in range(args.repeats):
            for row in rows:
                ids, = row["input_ids"]
                result = generate(args.url, ids, args.tokens, args.isolate_prefixes, args.measure_decode, args.stop_id)
                stream.write(json.dumps(dict(**row, repeat=repeat, **result)) + "\n")
                stream.flush()


if __name__ == "__main__":
    main()
