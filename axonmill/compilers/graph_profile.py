"""Measure kernel time by phase for a single-stream MuxRT greedy decoder."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


def prompt_blocks(tokens, limit, width=16):
    if tokens < 1 or not 1 <= limit <= 512 or width < 1:
        raise ValueError("invalid prefill configuration")
    blocks = []
    pos = 0
    while pos < tokens:
        tail = pos % width
        size = min(tokens-pos, limit, width-tail if tail else limit)
        blocks.append(size)
        pos += size
    return blocks


def summarize(lines, repeats, decode, prefill=1, gathers=None):
    if min(repeats, decode, prefill) < 1:
        raise ValueError("nonempty phases required")
    steps = prefill+decode
    expected = [1]*prefill if gathers is None else gathers
    if len(expected) != prefill:
        raise ValueError("invalid gather counts")
    pending = 0
    events = []
    for line in lines:
        # Parse the kernel itself. Parameter types can also mention graph::.
        match = re.fullmatch(
            r"(\d+) (\d+) (?:void )?(?:graph|muxrt::cuda::(?:projection|bf16_detail))::"
            r"(\w+)(<[\w:, -]+>)?\(.*\)", line.strip())
        if not match or int(match[2]) <= int(match[1]):
            raise ValueError("invalid, dropped or unrelated kernel activity")
        events.append((int(match[1]), int(match[2]), match[3], match[4] or ""))

    totals = {"prefill": Counter(), "decode": Counter()}
    launches = {phase: Counter() for phase in totals}
    variants = {phase: Counter() for phase in totals}
    variant_ns = {phase: Counter() for phase in totals}
    elapsed = Counter()
    phase_start = None
    setup_ns = setup_calls = 0
    previous = turns = 0
    start = None
    for begin, end, name, params in sorted(events):
        if begin < previous:
            raise ValueError("expected non-overlapping kernel intervals")
        previous = end
        if name == "pack_projection":
            if turns or start is not None:
                raise ValueError("weight packing during inference")
            setup_ns += end-begin
            setup_calls += 1
            continue
        phase = "decode" if turns % steps >= prefill else "prefill"
        if start is None:
            if name != ("feedback" if phase == "decode" else "gather_prompt"):
                raise ValueError("unexpected phase entry")
            start = begin
            if turns % steps in (0, prefill):
                phase_start = begin
            pending = expected[turns % steps]-1 if phase == "prefill" else 0
        elif pending:
            if name != "gather_prompt":
                raise ValueError("missing prompt gather")
            pending -= 1
        elif name in ("feedback", "gather_prompt"):
            raise ValueError("missing sampling boundary")
        # Exclude one complete warmup request.
        if turns >= steps:
            totals[phase][name] += end-begin
            launches[phase][name] += 1
            if params:
                variant = name + params.replace(" ", "")
                variants[phase][variant] += 1
                variant_ns[phase][variant] += end-begin
        if name == "argmax_token":
            if turns >= steps:
                totals[phase]["span"] += end-start
                if (turns+1) % steps in (0, prefill):
                    elapsed[phase] += end-phase_start
            turns += 1
            start = None
    if start is not None or turns != (repeats+1)*steps:
        raise ValueError("incomplete activity capture")
    result = dict(setup=dict(pack_projection=dict(launches=setup_calls, kernel_us=setup_ns/1000)))
    for phase, ns in totals.items():
        count = repeats*prefill if phase == "prefill" else repeats*decode
        span = ns.pop("span")
        # Per-step means obscure changes in the number of prompt blocks.
        # Include gaps within the phase, excluding the client handoff between phases.
        request = dict(span_us=elapsed[phase]/repeats/1000,
                       inter_step_gap_us=(elapsed[phase]-span)/repeats/1000,
                       kernel_us={k: v/repeats/1000 for k, v in ns.most_common()},
                       launches={k: launches[phase][k]/repeats for k in ns},
                       specializations={k: dict(launches=n/repeats, kernel_us=variant_ns[phase][k]/repeats/1000)
                                        for k, n in variants[phase].items()})
        result[phase] = dict(steps=count, mean_request=request, mean_span_us=span/count/1000,
                             mean_gap_us=(span-sum(ns.values()))/count/1000,
                             mean_kernel_us={k: v/count/1000 for k, v in ns.most_common()})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "package", "collector"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--prompt-tokens", type=int, default=16)
    parser.add_argument("--decode-steps", type=int, default=16)
    args = parser.parse_args()
    repeats, decode = 4, args.decode_steps
    graph = json.loads((args.package/"package/muxrt_model.json").read_text())["targets"]["cuda"]["worker_options"]["graph"]
    if (args.prompt_tokens < 1 or decode < 1 or args.prompt_tokens+decode > graph["nodes"][0]["shape"][0]
            or graph["prefix"]["page_rows"] != 16):
        parser.error("requires a greedy plan with 16-row pages with sufficient token capacity")
    blocks = prompt_blocks(args.prompt_tokens, graph["prefix"]["prefill_rows"])
    deploy = args.package/"deploy.json"
    jobs = [dict(id=str(i), task="forward", model="graph",
                 input=dict(token_ids=list(range(args.prompt_tokens)), max_new_tokens=decode+1))
            for i in range(repeats+1)]
    with tempfile.TemporaryDirectory() as folder:
        trace = Path(folder)/"events"
        env = dict(os.environ, MUXRT_CACHE=folder, CUDA_INJECTION64_PATH=str(args.collector.resolve()),
                   AXONMILL_ACTIVITY=str(trace))
        env.pop("PYTHONPATH", None)
        replies = subprocess.check_output([args.host, "run", deploy], text=True, env=env,
                                          input="".join(json.dumps(job)+"\n" for job in jobs), timeout=120)
        ids = [json.loads(line)["ok"]["token_ids"] for line in replies.splitlines()]
        if len(ids) != len(jobs) or len(ids[0]) != decode+1 or any(row != ids[0] for row in ids):
            raise ValueError("inconsistent generation during profiling")
        report = summarize(trace.read_text().splitlines(), repeats, decode, len(blocks),
                           [(n+15)//16 for n in blocks])
    mapping = json.loads((args.package/"mapping.json").read_text())
    report.update(prompt_tokens=args.prompt_tokens, prompt_blocks=blocks, decode_steps=decode, generated=ids[0],
                  graph_sha256=mapping["graph_sha256"],
                  weights_sha256=mapping["weights_sha256"],
                  worker_sha256=hashlib.sha256((args.package/"package/worker").read_bytes()).hexdigest())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
