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


PROJECTIONS = {"projection", "block_projection", "tiled_projection", "gated_projection"}


def projection_symbol(op):
    """Translate observed launch parameters into CUPTI's demangled specialization."""
    name = op["projection_kernel"]
    packed = op["packed"]
    if name not in PROJECTIONS or type(packed) is not bool or "projection_requests" in op:
        raise ValueError("expected a single-stream projection binding")
    layout = str(packed).lower()
    rows = "muxrt::cuda::projection::ContiguousRows"
    if name == "block_projection":
        return f"{name}<{layout}>"
    if name == "tiled_projection":
        return f"{name}<{op['tiles']},{layout},{rows}>"
    if name == "gated_projection" and packed:
        return f"{name}<{op['groups']},{op['tiles']},{rows}>"
    if packed or name != "projection":
        raise ValueError("invalid projection layout")
    return name


def binding_schedule(trace, phases, blocks, decode):
    schedule = []
    expected = ["prefill"]*len(blocks) + ["decode"]*decode
    if [step["phase"] for step in trace] != expected:
        raise ValueError("binding phases differ from measured workload")
    for step, count in zip(trace, blocks+[1]*decode, strict=True):
        operators = step["resources"]["operators"]
        order = [node["id"] for node in phases[step["phase"]]["nodes"]
                 if node["op"].split(".")[0] in ("linear", "gated")]
        records = [op for op in operators if "projection_kernel" in op]
        if (not order or operators[0]["rows"] != count
                or [f"n{op['node']}" for op in records] != order):
            raise ValueError("missing or reordered projection bindings")
        schedule.append([(projection_symbol(op), op["rows"], op["input_columns"], op["columns"], op["node"])
                         for op in records])
    return schedule


def summarize(lines, repeats, decode, prefill=1, gathers=None, bindings=None):
    if min(repeats, decode, prefill) < 1:
        raise ValueError("nonempty phases required")
    steps = prefill+decode
    expected = [1]*prefill if gathers is None else gathers
    if len(expected) != prefill:
        raise ValueError("invalid gather counts")
    if bindings is not None and len(bindings) != steps:
        raise ValueError("incomplete binding schedule")
    cursor = 0
    costs = Counter()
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
        if bindings is not None and name in PROJECTIONS:
            schedule = bindings[turns % steps]
            symbol = name + params.replace(" ", "")
            if cursor >= len(schedule) or symbol != schedule[cursor][0]:
                raise ValueError(f"projection mismatch at turn {turns}, launch {cursor}: {symbol}")
            if turns >= steps:
                costs[(phase, *schedule[cursor])] += end-begin
            cursor += 1
        # Exclude one complete warmup request.
        if turns >= steps:
            totals[phase][name] += end-begin
            launches[phase][name] += 1
            if params:
                variant = name + params.replace(" ", "")
                variants[phase][variant] += 1
                variant_ns[phase][variant] += end-begin
        if name == "argmax_token":
            if bindings is not None and cursor != len(bindings[turns % steps]):
                raise ValueError("missing projection launches")
            cursor = 0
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
    if bindings is not None:
        # Attribute by shape and specialization only after checking every launch.
        groups = {}
        counts = Counter(("prefill" if i < prefill else "decode", *entry)
                         for i, step in enumerate(bindings) for entry in step)
        for (phase, symbol, rows, inputs, outputs, node), ns in costs.items():
            key = (phase, symbol, rows, inputs, outputs)
            item = groups.setdefault(key, dict(phase=phase, kernel=symbol, rows=rows,
                inputs=inputs, outputs=outputs, nodes=[], launches_per_request=0, kernel_us_per_request=0))
            item["launches_per_request"] += counts[(*key, node)]
            item["nodes"].append(node)
            item["kernel_us_per_request"] += ns / repeats / 1000
        result["verified_projections"] = sorted(groups.values(),
            key=lambda item: -item["kernel_us_per_request"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "package", "collector"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--prompt-tokens", type=int, default=16)
    parser.add_argument("--decode-steps", type=int, default=16)
    parser.add_argument("--verify-projections", action="store_true",
                        help="check every GPU projection against a separate production-shape trace")
    args = parser.parse_args()
    repeats, decode = 4, args.decode_steps
    target = json.loads((args.package/"package/muxrt_model.json").read_text())["targets"]["cuda"]
    graph = target["worker_options"]["graph"]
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
        env.pop("MUXRT_MEASURE_WORKER_STEPS", None)
        replies = subprocess.check_output([args.host, "run", deploy], text=True, env=env,
                                          input="".join(json.dumps(job)+"\n" for job in jobs), timeout=120)
        ids = [json.loads(line)["ok"]["token_ids"] for line in replies.splitlines()]
        if len(ids) != len(jobs) or len(ids[0]) != decode+1 or any(row != ids[0] for row in ids):
            raise ValueError("inconsistent generation during profiling")
        bindings = None
        if args.verify_projections:
            isolated = dict(env, MUXRT_MEASURE_WORKER_STEPS="bindings")
            del isolated["CUDA_INJECTION64_PATH"], isolated["AXONMILL_ACTIVITY"]
            output = subprocess.check_output([args.host, "run", deploy], text=True, env=isolated,
                input=json.dumps(dict(jobs[0], trace=True))+"\n", timeout=120)
            row = json.loads(output)
            if row["ok"]["token_ids"] != ids[0]:
                raise ValueError("binding probe changed generation")
            phases = target["execution_plan"]["tasks"]["forward"]["phases"]
            bindings = binding_schedule(row["trace"], phases, blocks, decode)
        report = summarize(trace.read_text().splitlines(), repeats, decode, len(blocks),
                           [(n+15)//16 for n in blocks], bindings)
    if args.verify_projections:
        devices = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,compute_cap",
                                           "--format=csv,noheader"], text=True).splitlines()
        if len(devices) != 1 or not devices[0].strip():
            raise ValueError("expected one local NVIDIA GPU")
        report.update(hardware=devices[0], host_sha256=hashlib.sha256(args.host.read_bytes()).hexdigest(),
                      measured_requests=repeats)
    mapping = json.loads((args.package/"mapping.json").read_text())
    report.update(prompt_tokens=args.prompt_tokens, prompt_blocks=blocks, decode_steps=decode, generated=ids[0],
                  graph_sha256=mapping["graph_sha256"],
                  weights_sha256=mapping["weights_sha256"],
                  worker_sha256=hashlib.sha256((args.package/"package/worker").read_bytes()).hexdigest())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
