"""Measure kernel time by phase for a single-stream MuxRT greedy decoder."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
from statistics import median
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


EIGHT_OUTPUTS = {"narrow_projection": (4, 8, 12, 16, 32, 36), "narrow_prompt": (12, 16, 24, 32),
                 "narrow_block": (4, 8), "column_block": (4,), "paired_prompt": (8, 12, 16)}
PARALLEL = {"parallel_projection", "parallel_prompt", "mixed_projection"}
PROJECTIONS = set(EIGHT_OUTPUTS) | PARALLEL | {"projection", "block_projection", "tiled_projection",
                                   "gated_projection", "split_gate"}


def projection_symbol(op):
    """Translate observed launch parameters into CUPTI's demangled specialization."""
    name = op["projection_kernel"]
    packed = op["packed"]
    if name not in PROJECTIONS or type(packed) is not bool or "projection_requests" in op:
        raise ValueError("expected a single-stream projection binding")
    layout = str(packed).lower()
    rows = "muxrt::cuda::projection::ContiguousRows"
    if name in PARALLEL:
        if not packed or "parallel_columns" not in op:
            raise ValueError("missing parallel binding")
        if name == "mixed_projection":
            return f"{name}<{str(op['rows'] == 1).lower()}>"
        if name == "parallel_prompt":
            return f"{name}<{op['tiles']},{2 if op['rows'] >= 96 else 1}>"
        return f"{name}<{op['tiles']}>"
    if name in EIGHT_OUTPUTS:
        single = name == "narrow_projection"
        if name == "paired_prompt" and (type(op["rows"]) is not int or op["rows"] < 96):
            raise ValueError("invalid paired prompt rows")
        block = name in ("narrow_block", "column_block")
        count = op["groups" if block else "tiles"]
        if (not packed or type(count) is not int or count not in EIGHT_OUTPUTS[name]
                or any(type(op[k]) is not int or op[k] <= 0 for k in ("rows", "columns", "input_columns"))
                or (op["rows"] == 1) != single or op["columns"] % 32):
            raise ValueError("invalid eight-output projection")
        k = op["input_columns"]
        if k < 512 or (k % 256 and k % 192):
            raise ValueError("invalid eight-output projection width")
        if name == "column_block" and (op["rows"] <= 15*32 or k < 3072 or op["columns"]//32 > 65535):
            raise ValueError("invalid column-first projection grid")
        # Older workers use eight tiles as the alternate decode kernel.
        if not block and count != 4:
            if single and count in (32, 36):
                valid = k == 16*count
            elif count in (24, 32):
                valid = op["rows"] < 32 and k % (16*count) == 0 and (count == 24 or k % 384 != 0)
            elif name == "paired_prompt":
                valid = k % (16*count) == 0 and (count != 8 or (k >= 1024 and k % 256 == 0 and k % 192 != 0))
            elif count == 8:
                valid = k >= 1024 and k % 256 == 0
            else:
                valid = count == (16 if k % 256 == 0 else 12)
            if not valid:
                raise ValueError("invalid eight-output projection depth")
        return f"{name}<{count}>"
    if name == "block_projection":
        if "groups" not in op:
            return f"{name}<{layout}>"  # pre-grid worker
        groups = op["groups"]
        if type(groups) is not int or groups not in (4, 8) or (groups == 8 and not packed):
            raise ValueError("invalid projection groups")
        return f"{name}<{layout},{groups}>"
    if name == "tiled_projection":
        return f"{name}<{op['tiles']},{layout},{rows}>"
    if name == "split_gate" and packed:
        return f"{name}<{op['tiles']}>"
    if name == "gated_projection" and packed:
        return f"{name}<{op['groups']},{op['tiles']},{rows}>"
    if packed or name != "projection":
        raise ValueError("invalid projection layout")
    return name


def check_omission(operators, expected):
    marked = [op for op in operators if "skipped_prompt_logits" in op]
    if (len(marked) != int(expected is not None) or
            any(op["skipped_prompt_logits"] is not True or op["rows"] != 0 or
                f"n{op['node']}" != expected for op in marked)):
        raise ValueError("unexpected prompt projection omission")


def joint_depth(rows, k, n, sm):
    """Default load group for one branch, or None when it requires a separate grid."""
    if n//16 > (3 if k < 768 else 2)*sm:
        return None
    if rows == 1:
        return 36 if k == 576 and n//8 <= 4*sm else 4
    if rows >= 32 and ((rows+31)//32)*(n//32) >= 256:
        return None
    if rows >= 96 and k % 192 == 0 and ((rows+7)//8)*(n//32) <= 8*sm:
        return 12
    return 16 if k % 256 == 0 else 12


def projection_bindings(op, parallel, count):
    if not parallel:
        if "projection_planes" in op:
            raise ValueError("unexpected parallel projection")
        return [op]
    widths, planes = op.get("parallel_columns"), op.get("projection_planes")
    if (not isinstance(widths, list) or len(widths) != 2
            or any(type(n) is not int or n <= 0 or n % 32 for n in widths)
            or op["columns"] != sum(widths) or op["rows"] != count
            or "projection_kernel" in op or not isinstance(planes, list)
            or any(p["packed"] is not True for p in planes)):
        raise ValueError("invalid parallel projection layout")
    k, sm = op["input_columns"], op["multiprocessors"]
    if len(planes) == 1:
        p = planes[0]
        expected = "parallel_projection" if count == 1 else "parallel_prompt"
        if (type(count) is not int or count < 1 or p["columns"] != sum(widths)
                or type(sm) is not int or sm <= 0 or type(k) is not int or k < 512 or (k % 256 and k % 192)):
            raise ValueError("invalid joint projection launch")
        if p["projection_kernel"] == "mixed_projection":
            small, large = sorted(widths)
            if (count >= 96 or k < 768 or k % 256 or "tiles" in p or "groups" in p
                    or not small//16 <= 2*sm < large//16 <= 4*sm
                    or (count >= 32 and ((count+31)//32)*(large//32) >= 256)):
                raise ValueError("invalid mixed projection grid")
        elif (p["projection_kernel"] != expected or type(p.get("tiles")) is not int
              or any(p["tiles"] != joint_depth(count, k, n, sm) for n in widths)):
            raise ValueError("invalid joint projection launch")
    elif [p["columns"] for p in planes] != widths or any(
            p["projection_kernel"] in PARALLEL for p in planes):
        raise ValueError("invalid split projection launches")
    return [dict(p, rows=count, input_columns=k, node=op["node"], parallel_columns=widths) for p in planes]


def binding_schedule(trace, phases, blocks, decode, skip_prompt_logits=False, prompt_tail=None):
    schedule = []
    expected = ["prefill"]*len(blocks) + ["decode"]*decode
    if [step["phase"] for step in trace] != expected:
        raise ValueError("binding phases differ from measured workload")
    for step, count in zip(trace, blocks+[1]*decode, strict=True):
        operators = step["resources"]["operators"]
        order = [node["id"] for node in phases[step["phase"]]["nodes"]
                 if node["op"].split(".")[0] in ("linear", "gated", "parallel_linear")]
        parallel = {n["id"] for n in phases[step["phase"]]["nodes"] if n["op"].startswith("parallel_linear.")}
        records = [op for op in operators if "projection_kernel" in op or "projection_planes" in op]
        omit = skip_prompt_logits and len(schedule) < len(blocks)-1
        check_omission(operators, order[-1] if omit and order else None)
        active = order[:-1] if omit else order
        tail = [op for op in operators if "skipped_prompt_tail" in op]
        skipped = []
        if omit and prompt_tail is not None:
            active = [name for name in active if int(name[1:]) < prompt_tail]
            skipped = [node["id"] for node in phases["prefill"]["nodes"]
                       if node["id"].startswith("n") and prompt_tail <= int(node["id"][1:]) < int(order[-1][1:])]
        if ([f"n{op['node']}" for op in tail] != skipped or
                any(op["skipped_prompt_tail"] is not True or op["rows"] != 0 for op in tail)):
            raise ValueError("unexpected prompt tail omission")
        if (not order or operators[0]["rows"] != count
                or [f"n{op['node']}" for op in records] != active):
            raise ValueError("missing or reordered projection bindings")
        launches = []
        for record in records:
            paired = f"n{record['node']}" in parallel
            planes = projection_bindings(record, paired, count)
            for i, op in enumerate(planes):
                launch = (projection_symbol(op), op["rows"], op["input_columns"], op["columns"], op["node"])
                if paired:
                    launch += (tuple(op["parallel_columns"]), -1 if len(planes) == 1 else i)
                launches.append(launch)
        schedule.append(launches)
    return schedule


def attention_variant(params, queries, width, rows, end):
    """Decode old two-parameter kernels and the block softmax specialization."""
    variant = params.replace(" ", "")
    workers = 0
    if variant.count(",") == 2:
        if variant == f"<1,{width},512>" and rows == queries == 1 and width in (64, 128) and 192 <= end <= 1024:
            return width, 512
        if not variant.endswith(",0>"):
            raise ValueError("incompatible attention worker count")
        variant = variant[:-3] + ">"
    if variant in (f"<{queries}>", f"<{queries},false>", f"<{queries},0>"):
        return 0, workers
    if ((queries == 8 or rows == 1) and width in (64, 128) and
            (variant == f"<{queries},{width}>" or (queries == 1 and variant == "<1,true>" and width == 64))):
        return width, workers
    raise ValueError("incompatible attention specialization")


def attention_binding(name, params, queries, width, rows, end, sdpa=False):
    # New workers encode the arithmetic as the fourth template argument.
    variant = params.replace(" ", "")
    if sdpa:
        if name != "causal_attention" or variant != f"<{queries},0,0,true>":
            raise ValueError("expected standard SDPA arithmetic")
        return 0, 0, 0
    if variant.count(",") == 3 and variant.endswith(",false>"):
        params = variant[:-7] + ">"

    if name == "direct_attention":
        if params != "<64>" or width != 64 or queries != 1 or not 1 <= end <= 128:
            raise ValueError("incompatible short direct attention")
        return 0, 0, width
    return (*attention_variant(params, queries, width, rows, end), 0)


def grouped_queries(first, rows, width):
    return rows//8*8 if width%16 == 0 and first%8 == 0 and first+rows <= 1024 else 0


class PrefillAttention:
    """Correlate grouped and single-query kernels with prompt blocks and head widths."""
    def __init__(self, graph, blocks):
        self.arithmetic = []
        self.expected = []
        self.cursor = 0
        self.schedule = {}
        self.time = Counter()
        narrowed = set(graph.get("prefix", {}).get("last_rows", ()))
        first = 0
        for rows in blocks:
            end = first+rows
            launches = []
            arithmetic = []
            tail = graph.get("prefix", {}).get("prompt_tail") if len(self.expected) < len(blocks)-1 else None
            for i, node in enumerate(graph["nodes"][:tail]):
                if node["op"] not in ("causal_gqa", "causal_sdpa"):
                    continue
                width = node["width"]
                arithmetic.append(node["op"] == "causal_sdpa")
                if f"n{i}" in narrowed:
                    launches.append((end-1, 1, width, 1))
                    continue
                grouped = grouped_queries(first, rows, width)
                if grouped:
                    launches.append((first, grouped, width, 8))
                if grouped < rows:
                    if grouped:
                        arithmetic.append(arithmetic[-1])
                    launches.append((first+grouped, rows-grouped, width, 1))
            self.expected.append(launches)
            self.arithmetic.append(arithmetic)
            first = end

    def observe(self, step, measured, name, params, ns):
        launches = self.expected[step]
        if name in ("argmax_token", "clear_feedback"):
            if self.cursor != len(launches):
                raise ValueError("missing prefill attention launch")
            self.cursor = 0
            return
        if name not in ("causal_attention", "direct_attention"):
            return
        if self.cursor >= len(launches):
            raise ValueError("unexpected prefill attention launch")
        first, rows, width, queries = launches[self.cursor]
        fixed, workers, direct = attention_binding(name, params, queries, width, rows, first+rows,
                                                   self.arithmetic[step][self.cursor])
        key = (step, self.cursor)
        binding = (first, rows, width, queries, fixed or direct, workers, direct)
        if self.schedule.setdefault(key, binding) != binding:
            raise ValueError("unstable prefill attention binding")
        if measured:
            self.time[binding] += ns
        self.cursor += 1

    def report(self, repeats):
        return [dict(first=k[0], rows=k[1], head_width=k[2], queries=k[3], fixed_width=k[4],
                     launches=count, kernel_us=self.time[k]/repeats/1000,
                     **({"softmax_threads": k[5]} if k[5] else {}),
                     **({"direct_width": k[6]} if k[6] else {}))
                for k, count in sorted(Counter(self.schedule.values()).items())]


class DecodeAttention:
    """Validate one kernel per causal node and decode turn, including warmup."""
    def __init__(self, graph, prompt_tokens):
        self.widths = [node["width"] for node in graph["nodes"] if node["op"] in ("causal_gqa", "causal_sdpa")]
        self.sdpa = [node["op"] == "causal_sdpa" for node in graph["nodes"]
                     if node["op"] in ("causal_gqa", "causal_sdpa")]
        self.prompt = prompt_tokens
        self.cursor = 0
        self.schedule = {}
        self.time = Counter()

    def observe(self, step, measured, name, params, ns):
        if name == "argmax_token":
            if self.cursor != len(self.widths):
                raise ValueError("missing decode attention launch")
            self.cursor = 0
            return
        if name not in ("causal_attention", "direct_attention"):
            return
        if self.cursor >= len(self.widths):
            raise ValueError("unexpected decode attention launch")
        width = self.widths[self.cursor]
        staged = attention_binding(name, params, 1, width, 1, self.prompt+step+1, self.sdpa[self.cursor])
        key = (step, self.cursor)
        if self.schedule.setdefault(key, staged) != staged:
            raise ValueError("unstable decode attention binding")
        if measured:
            self.time[step, width, staged] += ns
        self.cursor += 1

    def report(self, repeats):
        counts = Counter((step, self.widths[index], staged)
                         for (step, index), staged in self.schedule.items())
        return [dict(context=self.prompt+step+1, head_width=width, staged_width=staged[0],
                     **({"softmax_threads": staged[1]} if staged[1] else {}),
                     **({"direct_width": staged[2]} if staged[2] else {}),
                     launches=count, kernel_us=self.time[step, width, staged]/repeats/1000)
                for (step, width, staged), count in sorted(counts.items())]


def _gap_stats(samples):
    if not samples:
        return {"count": 0, "total_us": 0}
    ordered = sorted(samples)
    return dict(count=len(samples), total_us=sum(samples)/1000,
                median_us=median(ordered)/1000,
                p95_us=ordered[math.ceil(0.95*len(samples))-1]/1000,
                max_us=ordered[-1]/1000)


def decode_gaps(markers, events, repeats, prefill, decode):
    """Split same-request decode gaps on the CUPTI clock, excluding warmup and first-token handoff."""
    steps = prefill+decode
    starts = [begin for begin, _, name, _ in events if name == "feedback"]
    ends = [end for _, end, name, _ in events if name in ("argmax_token", "clear_feedback")]
    if len(starts) != (repeats+1)*decode or len(ends) != (repeats+1)*steps:
        raise ValueError("incomplete GPU turn boundaries")
    records = iter(markers)
    samples = {name: [] for name in ("sample_to_ready", "worker_reply", "round_trip", "prepare", "launch")}
    previous = 0
    for index, end in enumerate(ends):
        request, step = divmod(index, steps)
        names = ["parsed", "copy", "ready", "reply"]
        if step >= prefill:
            names.insert(1, "submit")
        row = {}
        for name in names:
            fields = next(records, "").split()
            if len(fields) != 2 or fields[1] != name or int(fields[0]) < previous:
                raise ValueError("missing or unordered worker marker")
            previous = row[name] = int(fields[0])
        if not row["parsed"] <= end <= row["ready"]:
            raise ValueError("sampling outside worker turn")
        if step >= prefill:
            begin = starts[request*decode+step-prefill]
            if not row["submit"] <= begin <= end:
                raise ValueError("feedback outside worker turn")
            if request and step > prefill:
                points = (ends[index-1], last["ready"], last["reply"], row["parsed"], row["submit"], begin)
                for group, a, b in zip(samples.values(), points[:-1], points[1:], strict=True):
                    group.append(b-a)
        last = row
    if next(records, None) is not None:
        raise ValueError("extra worker marker")
    return {k: _gap_stats(v) for k, v in samples.items()}


def split_activity(lines):
    """Require explicit collector support before reporting a zero copy count."""
    if lines.count("memcpy-v1") != 1:
        raise ValueError("expected one copy-enabled collector")
    kernels, copies = [], []
    for line in lines:
        if line == "memcpy-v1":
            continue
        if " copy " not in line:
            kernels.append(line)
            continue
        match = re.fullmatch(r"(\d+) (\d+) copy (\d+) (\d+)", line)
        if not match or int(match[2]) <= int(match[1]):
            raise ValueError("invalid copy activity")
        copies.append(tuple(map(int, match.groups())))
    return kernels, copies


def parse_activity(lines):
    events = []
    for line in lines:
        # Parse the kernel itself. Parameter types can also mention graph::.
        match = re.fullmatch(
            r"(\d+) (\d+) (?:void )?(?:graph::|muxrt::cuda::(?:projection|bf16_detail)::"
            r"|muxrt::cuda::greedy::(?=argmax<true, *__nv_bfloat16>))"
            r"(\w+)(<[\w:, -]+>)?\(.*\)", line.strip())
        if not match or int(match[2]) <= int(match[1]):
            raise ValueError("invalid, dropped or unrelated kernel activity")
        events.append((int(match[1]), int(match[2]), match[3], match[4] or ""))
    return events


def page_schedule(target, blocks, decode, mode):
    """One directory kernel per state and new physical run, including feedback."""
    groups = target["state_spec"]["groups"]
    states = target["execution_plan"]["states"]
    if (mode not in ("eager", "deferred") or not states or "sample" not in states
            or len(states) != len(groups) or {s["group"] for s in states.values()} != set(range(len(groups)))
            or any(not group["format"].startswith("paged-rows-v1-16-") for group in groups)):
        raise ValueError("expected one paged group per decoder state")
    position = 0
    calls = []
    for count in [*blocks, *([1]*decode)]:
        if count <= 0 or (position % 16 and count > 16 - position % 16):
            raise ValueError("invalid page run")
        allocate = position % 16 == 0 and (position > 0 or mode == "eager")
        calls.append(len(states) if allocate else 0)
        position += count
    return calls


class OverlappingKernels(ValueError):
    """The trace cannot be attributed to a single serial schedule."""


def _intervals(events, durations):
    """Partition one step by the active kernel names, including nested intervals."""
    active = Counter()
    previous = events[0][0]
    for at, delta, name in sorted(events):
        if at > previous and active:
            durations[tuple(sorted(active.elements()))] += at-previous
        active[name] += delta
        if not active[name]:
            del active[name]
        previous = at


def summarize(lines, repeats, decode, prefill=1, gathers=None, bindings=None, attention=None,
              prefill_attention=None, skip_prompt_logits=False, page_maps=None, copies=None,
              decode_overlap=False):
    if decode_overlap and bindings is not None:
        raise ValueError("overlap diagnostics cannot attribute projections by launch order")
    durations = Counter()
    edges = []
    if min(repeats, decode, prefill) < 1:
        raise ValueError("nonempty phases required")
    steps = prefill+decode
    expected = [1]*prefill if gathers is None else gathers
    if len(expected) != prefill:
        raise ValueError("invalid gather counts")
    if bindings is not None and len(bindings) != steps:
        raise ValueError("incomplete binding schedule")
    if page_maps is not None and len(page_maps) != steps:
        raise ValueError("incomplete page schedule")
    cursor = 0
    costs = Counter()
    pending = 0
    events = parse_activity(lines)

    totals = {"prefill": Counter(), "decode": Counter()}
    launches = {phase: Counter() for phase in totals}
    variants = {phase: Counter() for phase in totals}
    variant_ns = {phase: Counter() for phase in totals}
    elapsed = Counter()
    windows = {phase: [] for phase in totals}
    gaps = {phase: {"with_map_pages": [], "without_map_pages": []} for phase in totals}
    phase_start = None
    setup_ns, setup_calls = Counter(), Counter()
    partial = False
    previous = turns = 0
    start = None
    for begin, end, name, params in sorted(events):
        overlap_mode = decode_overlap and turns % steps >= prefill
        # Each measured interval must stay inside one decoder turn. A nested
        # kernel must never move the enclosing step's right edge backwards.
        closes_early = name == "argmax_token" and end < previous
        if begin < previous and (not overlap_mode or start is None or closes_early):
            raise OverlappingKernels("expected non-overlapping kernel intervals")
        idle = begin - previous
        previous = max(previous, end)
        if partial and name != "argmax_token":
            raise ValueError("unfinished greedy reduction")
        partial = name == "argmax"
        if name in ("pack_projection", "pack_projection_wide"):
            if turns or start is not None:
                raise ValueError("weight packing during inference")
            setup_ns[name] += end-begin
            setup_calls[name] += 1
            continue
        phase = "decode" if turns % steps >= prefill else "prefill"
        if start is None:
            if name != ("feedback" if phase == "decode" else "gather_prompt"):
                raise ValueError("unexpected phase entry")
            start = begin
            mapped = 0
            gap = idle if turns >= steps and turns % steps not in (0, prefill) else None
            if turns % steps in (0, prefill):
                phase_start = begin
            pending = expected[turns % steps]-1 if phase == "prefill" else 0
            # Legacy workers issued one untyped gather per KV page. New
            # workers encode the input packet capacity in the kernel name.
            if name == "gather_prompt" and params:
                if params != ("<512>" if pending else "<16>"):
                    raise ValueError("unexpected prompt packet capacity")
                pending = 0
        elif pending:
            if name != "gather_prompt" or params:
                raise ValueError("missing prompt gather")
            pending -= 1
        elif name in ("feedback", "gather_prompt"):
            raise ValueError("missing sampling boundary")
        if name == "map_pages":
            mapped += 1
        if prefill_attention is not None and phase == "prefill":
            prefill_attention.observe(turns % steps, turns >= steps, name, params, end-begin)
        if attention is not None and phase == "decode":
            attention.observe(turns % steps - prefill, turns >= steps, name, params, end-begin)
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
            if overlap_mode:
                edges.extend(((begin, 1, name), (end, -1, name)))
            category = "causal_attention" if name == "direct_attention" else name
            totals[phase][category] += end-begin
            launches[phase][category] += 1
            if params:
                variant = name + params.replace(" ", "")
                variants[phase][variant] += 1
                variant_ns[phase][variant] += end-begin
        if name in ("argmax_token", "clear_feedback"):
            if (name == "clear_feedback") != (skip_prompt_logits and turns % steps < prefill-1):
                raise ValueError("wrong prompt sampling boundary")
            if page_maps is not None and mapped != page_maps[turns % steps]:
                raise ValueError(f"page mapping mismatch at turn {turns}: observed {mapped}")
            if bindings is not None and cursor != len(bindings[turns % steps]):
                raise ValueError("missing projection launches")
            cursor = 0
            if turns >= steps:
                if gap is not None:
                    group = "with_map_pages" if mapped else "without_map_pages"
                    gaps[phase][group].append(gap)
                if overlap_mode:
                    _intervals(edges, durations)
                    edges.clear()
                totals[phase]["span"] += end-start
                if (turns+1) % steps in (0, prefill):
                    elapsed[phase] += end-phase_start
                    windows[phase].append((phase_start, end))
            turns += 1
            start = None
    if start is not None or turns != (repeats+1)*steps:
        raise ValueError("incomplete activity capture")
    result = dict(setup={name: dict(launches=setup_calls[name], kernel_us=setup_ns[name]/1000)
                         for name in ("pack_projection", "pack_projection_wide")})
    for phase, ns in totals.items():
        count = repeats*prefill if phase == "prefill" else repeats*decode
        span = ns.pop("span")
        samples = gaps[phase]
        if sum(map(len, samples.values())) != count-repeats or sum(map(sum, samples.values())) != elapsed[phase]-span:
            raise ValueError("inconsistent inter-step timing")
        # Per-step means obscure changes in the number of prompt blocks.
        # Include gaps within the phase, excluding the client handoff between phases.
        request = dict(span_us=elapsed[phase]/repeats/1000,
                       inter_step_gap_us=(elapsed[phase]-span)/repeats/1000,
                       kernel_us={k: v/repeats/1000 for k, v in ns.most_common()},
                       launches={k: launches[phase][k]/repeats for k in ns},
                       specializations={k: dict(launches=n/repeats, kernel_us=variant_ns[phase][k]/repeats/1000)
                                        for k, n in variants[phase].items()})
        busy = sum(ns.values())
        if decode_overlap and phase == "decode":
            if sum(len(k)*v for k, v in durations.items()) != busy:
                raise ValueError("inconsistent kernel durations")
            busy = sum(durations.values())
            overlap = {"+".join(k): v/repeats/1000 for k, v in sorted(durations.items()) if len(k) > 1}
            request.update(kernel_union_us=busy/repeats/1000, overlap_us=sum(overlap.values()),
                           overlap_by_kernels_us=overlap, peak_concurrency=max(map(len, durations)),
                           kernel_fraction=busy/elapsed[phase])
        if copies is not None:
            # A copy can overlap kernel work. Never subtract it from the gaps.
            hits = [(a, b, size) for start, stop in windows[phase]
                    for a, b, _, size in copies if a < stop and b > start]
            if any(not any(lo <= a < b <= hi for lo, hi in windows[phase]) for a, b, _ in hits):
                raise ValueError("copy crosses phase boundary")
            request.update(kernel_fraction=busy / elapsed[phase],
                           copy_count=len(hits)/repeats, copy_bytes=sum(c[2] for c in hits)/repeats)
        result[phase] = dict(steps=count, mean_request=request, mean_span_us=span/count/1000,
                             step_gaps={k: _gap_stats(v) for k, v in samples.items()},
                             mean_gap_us=(span-busy)/count/1000,
                             mean_sampling_us=(ns["argmax"]+ns["argmax_token"])/count/1000,
                             mean_kernel_us={k: v/count/1000 for k, v in ns.most_common()})
    if attention is not None:
        result["decode_attention"] = attention.report(repeats)
    if prefill_attention is not None:
        result["prefill_attention"] = prefill_attention.report(repeats)
    if bindings is not None:
        # Attribute by shape and specialization only after checking every launch.
        groups = {}
        counts = Counter(("prefill" if i < prefill else "decode", *entry)
                         for i, step in enumerate(bindings) for entry in step)
        for (phase, symbol, rows, inputs, outputs, node, *plane), ns in costs.items():
            key = (phase, symbol, rows, inputs, outputs)
            item = groups.setdefault((*key, *plane), dict(phase=phase, kernel=symbol, rows=rows,
                inputs=inputs, outputs=outputs, nodes=[], launches_per_request=0, kernel_us_per_request=0))
            if plane:
                item.update(parallel_columns=list(plane[0]), plane=plane[1])
            item["launches_per_request"] += counts[(*key, node, *plane)]
            item["nodes"].append(node)
            item["kernel_us_per_request"] += ns / repeats / 1000
        result["verified_projections"] = sorted(groups.values(),
            key=lambda item: -item["kernel_us_per_request"])
    return result


def verify_packing(setup, graph, mapping):
    """Check load-time stripes against the worker offer without assuming its memory limit."""
    layouts = mapping.get("projection_layouts", {}).get("weights", {})
    wide = {key: item["staging_bytes"] for key, item in layouts.items() if "staging_bytes" in item}
    launches = total = peak = 0
    for key, size in wide.items():
        n, k = graph["constants"][key]["shape"]
        extent = n*k*2
        if (layouts[key]["layout"] != "packed" or type(size) is not int
                or size <= 0 or size > extent or size % (2*k)):
            raise ValueError("invalid projection staging extent")
        launches += (extent+size-1)//size
        peak = max(peak, size)
        total += extent
    if setup["pack_projection_wide"]["launches"] != launches:
        raise ValueError("wide projection packing does not match inspected layouts")
    return dict(weights=len(wide), staging_bytes=peak, copy_back_bytes=total)


def check_paired_choice(op, count, index):
    """Validate the load-depth search, including older two-choice workers."""
    rows, k, n = op["rows"], op["input_columns"], op["columns"]
    name = op["projection_kernel"]
    if name == "narrow_prompt" and count == 2:
        return  # Workers predating the two-warp implementation.
    extra = k % 256 == 0 and (k % 192 == 0 or k >= 1024)
    if count != 2 and not (count == 3 and extra):
        raise ValueError("invalid paired prompt candidate count")
    block_index = 0 if ((rows+31)//32)*(n//32) >= 256 else 1
    # Column-first kernels postdate the third candidate. Older narrow
    # kernels are still valid in historical two-choice traces.
    if name == "column_block" and count != 2 + int(extra):
        raise ValueError("incomplete column-first timing")
    expected = ("narrow_block", "column_block") if index == block_index else ("paired_prompt",)
    if name not in expected:
        raise ValueError("inconsistent paired prompt kernel")
    if name == "paired_prompt" and extra:
        depth = op["tiles"]
        if (count == 2 and depth != 16) or (k % 192 and (depth == 8) != (index == 2)):
            raise ValueError("inconsistent paired prompt depth")


def decode_depths(op):
    """Mirror the single-row CUDA candidate order for the reported device."""
    k = op["input_columns"]
    if k == 512:
        return (4, 16, 32)
    sm = op.get("multiprocessors")
    if k != 576 or type(sm) is not int or sm < 1:
        raise ValueError("invalid decode device or reduction width")
    return (36, 12, 4) if op["columns"]//8 <= 4*sm else (4, 12, 36)


def projection_choices(trace, *, records=False):
    """Audit the worker's decisions without reading any private cache format."""
    choices = {}
    for step in trace:
        for op in step["resources"]["operators"]:
            if "selection" not in op:
                continue
            # A fused gate consumes two panels even when its matrix dimensions
            # match a plain linear. Block and tiled remain one linear family.
            key = (op["rows"], op["input_columns"], op["columns"],
                   op["projection_kernel"] in ("gated_projection", "split_gate"),
                   op["projection_kernel"] in EIGHT_OUTPUTS)
            prompt_gate = key[3] and key[0] != 1
            if prompt_gate:
                # Gate calibration covers complete prompt blocks. Partial
                # prompt tails and scattered requests use untimed dispatch.
                rows, k, n = key[:3]
                tile = (op.get("groups"), op.get("tiles"))
                if (any(type(x) is not int or x <= 0 for x in (rows, k, n, *tile))
                        or rows < 32 or k % 64 or n % 32 or op["projection_kernel"] != "gated_projection"
                        or tile not in {(1, 4), (2, 2), (4, 6 if k % 96 == 0 else 4)}):
                    raise ValueError("invalid prompt gate binding")
            item = dict(rows=key[0], inputs=key[1], outputs=key[2], status=op["selection"],
                        kernel=projection_symbol(op))
            short = key[4] and 1 < key[0] < 32
            deep = short and op.get("tiles") in (24, 32)
            if (op["projection_kernel"] == "paired_prompt" and op["tiles"] == 8
                    and item["status"] != "restored"):
                raise ValueError("uncalibrated paired prompt depth")
            if (op["projection_kernel"] == "narrow_projection" and item["status"] == "miss"
                    and (op["tiles"] in (32, 36) or ("multiprocessors" in op and key[1] in (512, 576)))
                    and op["tiles"] != decode_depths(op)[0]):
                raise ValueError("uncalibrated decode load depth")
            if deep and item["status"] != "restored":
                raise ValueError("uncalibrated short prompt depth")
            if item["status"] == "restored":
                times, index = op["medians_ms"], op["candidate"]
                if (not isinstance(times, list) or len(times) < 2 or type(index) is not int
                        or not 0 <= index < len(times)
                        or any(type(t) not in (int, float) or not math.isfinite(t) or t <= 0 for t in times)):
                    raise ValueError("invalid projection timing")
                if short and (op["projection_kernel"] != "narrow_prompt" or len(times) != 2
                              or index != int(deep)):
                    raise ValueError("inconsistent short prompt timing")
                if op["projection_kernel"] == "narrow_projection":
                    k = op["input_columns"]
                    # Two-choice workers predate complete reductions.
                    if len(times) == 3 and k in (512, 576):
                        if op["tiles"] != decode_depths(op)[index]:
                            raise ValueError("inconsistent decode load depth")
                    elif len(times) != 2 or op["tiles"] in (32, 36):
                        raise ValueError("invalid decode candidate count")
                if key[4] and key[0] >= 96:
                    check_paired_choice(op, len(times), index)
                if prompt_gate and len(times) != 3:
                    raise ValueError("incomplete prompt gate timing")
                item.update(medians_ms=times, candidate=index)
                if records:
                    name = op.get("timing_record")
                    if not isinstance(name, str) or not re.fullmatch(r"[0-9]{1,20}\.bin", name):
                        raise ValueError("expected a worker with timing record identifiers")
                    item["record"] = name
            elif item["status"] != "miss":
                raise ValueError("expected a cache-only projection trace")
            if choices.setdefault(key, item) != item:
                raise ValueError("inconsistent cache decision for projection shape")
    if not choices:
        raise ValueError("no eligible projection shapes or no tuning support")
    return list(choices.values())


def calibrate(command, env, job, *, observe=None):
    """Run isolated trials, then restart in read-only mode to check coverage."""
    def run(mode, count, trace=False):
        child = dict(env, MUXRT_GRAPH_TUNING=mode)
        if trace:
            child["MUXRT_MEASURE_WORKER_STEPS"] = "bindings"
        data = "".join(json.dumps(dict(job, id=str(i), trace=trace))+"\n" for i in range(count))
        raw = subprocess.check_output(command, input=data, env=child, text=True, timeout=300)
        replies = list(map(json.loads, raw.splitlines()))
        if len(replies) != count or any("ok" not in row for row in replies):
            raise ValueError("incomplete calibration run")
        return replies

    reference = run("off", 1)[0]["ok"]["token_ids"]
    for requests in (0, 24, 48):
        if requests:
            if any(r["ok"]["token_ids"] != reference for r in run("calibrate", requests)):
                raise ValueError("calibration changed generation")
        probe = run("reuse", 1, True)[0]
        if probe["ok"]["token_ids"] != reference:
            raise ValueError("restoring projection timings changed generation")
        if observe is not None:
            result = observe(probe["trace"])
            if result is not None:
                return result
            continue
        choices = projection_choices(probe["trace"])
        if all(item["status"] == "restored" for item in choices):
            return reference
    raise ValueError("projection calibration incomplete after two trials")


def qualify(control, trial, minimum_gain=5):
    """Require independent GPU evidence for every dispatch changed by event timing."""
    if any("kernel_union_us" in r.get("decode", {}).get("mean_request", {}) for r in (control, trial)):
        raise ValueError("overlap diagnostics cannot qualify a dispatch")
    if type(minimum_gain) is not int or not 5 <= minimum_gain < 100:
        raise ValueError("minimum gain must be 5..99 percent")
    for key in ("hardware", "host_sha256", "worker_sha256", "weights_sha256", "graph_sha256", "plan_sha256",
                "prompt_tokens", "decode_steps", "generated", "measured_requests"):
        if control[key] != trial[key]:
            raise ValueError(f"projection comparison changed {key}")

    changes = projection_changes(control, trial)
    for c in changes:
        c["passed"] = c["after_us"] < (100-minimum_gain)/100*c["before_us"]
    accepted = bool(changes) and all(c["passed"] for c in changes)
    return dict(accepted=accepted, minimum_gain_percent=minimum_gain, changes=changes)


def projection_sites(report):
    """Match complete logical branches while retaining physical CUPTI totals in the report."""
    sites = {}
    for row in report["verified_projections"]:
        widths = tuple(row.get("parallel_columns", ()))
        plane = row.get("plane")
        joint = row["kernel"].partition("<")[0] in PARALLEL
        if joint or "parallel_columns" in row or "plane" in row:
            if (len(widths) != 2 or any(type(n) is not int or n <= 0 or n % 32 for n in widths)
                    or type(plane) is not int or plane not in (-1, 0, 1) or joint != (plane == -1)
                    or row["outputs"] != (sum(widths) if joint else widths[plane])):
                raise ValueError("invalid parallel projection site")
        key = (row["phase"], row["rows"], row["inputs"], sum(widths) or row["outputs"],
               row["launches_per_request"], tuple(row["nodes"]), widths)
        parts = sites.setdefault(key, {})
        if plane in parts or not math.isfinite(row["kernel_us_per_request"]) or row["kernel_us_per_request"] <= 0:
            raise ValueError("invalid projection profile")
        parts[plane] = row

    result = {}
    for key, parts in sites.items():
        if parts.keys() == {0, 1}:
            left, right = parts[0], parts[1]
            result[key] = dict(left, outputs=sum(key[-1]), kernel=left["kernel"]+" + "+right["kernel"],
                               kernel_us_per_request=left["kernel_us_per_request"]+right["kernel_us_per_request"])
        elif parts.keys() in ({None}, {-1}):
            result[key] = next(iter(parts.values()))
        else:
            raise ValueError("incomplete parallel projection site")
    return result


def projection_changes(control, trial):
    """Compare matching launch sites after the caller verifies artifact identities."""
    before, after = projection_sites(control), projection_sites(trial)
    if before.keys() != after.keys():
        raise ValueError("projection sites changed")
    changes = []
    for key, row in after.items():
        old = before[key]
        if old["kernel"] == row["kernel"]:
            continue
        changes.append(dict(phase=row["phase"], rows=row["rows"], inputs=row["inputs"],
                            outputs=row["outputs"], baseline=old["kernel"], candidate=row["kernel"],
                            before_us=old["kernel_us_per_request"], after_us=row["kernel_us_per_request"]))
    return changes


def hardware():
    devices = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,compute_cap",
                                       "--format=csv,noheader"], text=True).splitlines()
    if len(devices) != 1 or not devices[0].strip():
        raise ValueError("expected one local NVIDIA GPU")
    return devices[0]


def shape_key(row, kernel="kernel"):
    return (row["rows"], row["inputs"], row["outputs"],
            row[kernel].startswith(("gated_projection<", "split_gate<")), row[kernel].partition("<")[0] in EIGHT_OUTPUTS)


def dispatch_policy(report):
    """Turn qualified timing choices into a proposal, never a deployment decision."""
    verdict = report["qualification"]
    if verdict["accepted"] is False:
        return None
    gain = verdict["minimum_gain_percent"]
    if verdict["accepted"] is not True or type(gain) is not int or not 5 <= gain < 100:
        raise ValueError("invalid dispatch qualification")
    changed = {}
    for c in verdict["changes"]:
        if c["passed"] is not True or not 0 < c["after_us"] < (100-gain)/100*c["before_us"]:
            raise ValueError("unqualified dispatch change")
        changed[shape_key(c, "candidate")] = c["candidate"]
    choices = {}
    for row in report["projection_choices"]:
        index = row.get("candidate", 0)
        if not index:
            continue
        key = shape_key(row)
        if (row["status"] != "restored" or type(index) is not int or index not in (1, 2)
                or index >= len(row["medians_ms"]) or changed.pop(key, None) != row["kernel"]):
            raise ValueError("dispatch choice disagrees with qualification")
        rows, inputs, outputs, gated, eight = key
        shape = ["packed8" if eight else "packed", rows, inputs, outputs, gated]
        choices[json.dumps(shape, separators=(",", ":"))] = index
    if changed or not choices:
        raise ValueError("incomplete dispatch choices")
    return dict(version=1, multiprocessors=report["multiprocessors"], choices=choices)


def shortlist(report, source, destination):
    """Drop an entire shape if its dispatch regresses in any phase."""
    changes = report["qualification"]["changes"]
    changed = {shape_key(c, "candidate"): c["candidate"] for c in changes}
    failed = {shape_key(c, "candidate") for c in changes if not c["passed"]}
    choices = report["projection_choices"]
    names = {row["record"] for row in choices}
    if len(names) != len(choices) or len({shape_key(row) for row in choices}) != len(choices):
        raise ValueError("duplicate projection record")
    if changed != {shape_key(row): row["kernel"] for row in choices if row["candidate"]}:
        raise ValueError("changed dispatch does not match timing choices")
    if not changed.keys() - failed:
        return None
    target = destination/"kernel-timings"
    target.mkdir(parents=True)
    expected = {}
    for row in choices:
        key = shape_key(row)
        if key in failed:
            expected[key] = None
            continue
        file = source/"kernel-timings"/row["record"]
        if file.is_symlink() or not file.is_file():
            raise ValueError("missing projection record")
        shutil.copyfile(file, target/file.name)
        expected[key] = row
    return expected


def check_shortlist(choices, expected):
    actual = {shape_key(row): row for row in choices}
    if len(actual) != len(choices) or actual.keys() != expected.keys():
        raise ValueError("projection coverage changed")
    for key, original in expected.items():
        if original is None:
            if actual[key]["status"] != "miss":
                raise ValueError("excluded record restored")
        elif actual[key] != original:
            raise ValueError("retained record changed")


def collect(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "package", "collector"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--prompt-tokens", type=int, default=16)
    parser.add_argument("--decode-steps", type=int, default=16)
    parser.add_argument("--verify-page-maps", choices=("eager", "deferred"),
                        help="check every page directory launch against actual prompt blocks and decode positions")
    parser.add_argument("--decode-overlap", action="store_true",
                        help="report the union of kernel intervals within each replayed decode step")
    parser.add_argument("--trace-copies", action="store_true",
                        help="count explicit CUDA copies inside each measured GPU phase")
    parser.add_argument("--worker-turns", action="store_true",
                        help="correlate CUPTI-clock markers from a private graph_turns worker")
    parser.add_argument("--verify-projections", action="store_true",
                        help="check every GPU projection against a separate production-shape trace")
    parser.add_argument("--gates-only", action="store_true",
                        help="isolate paired gate tuning from ordinary linear projections")
    parser.add_argument("--minimum-gain", type=int, default=5, metavar="PERCENT",
                        help="require each changed kernel to reduce elapsed time by more than this percentage")
    parser.add_argument("--filter-regressions", action="store_true",
                        help="retest a clean cache containing only independently qualified choices")
    tuning = parser.add_mutually_exclusive_group()
    tuning.add_argument("--calibrate-projections", type=Path, metavar="CACHE",
                        help="measure eligible choices, restart, then profile the restored bindings")
    tuning.add_argument("--reuse-projections", type=Path, metavar="CACHE",
                        help="profile cached choices without measuring missing entries")
    args = parser.parse_args(argv)
    cache = args.calibrate_projections or args.reuse_projections
    if args.decode_overlap and (cache or args.verify_projections or args.worker_turns):
        parser.error("--decode-overlap is diagnostic only and requires no projection or worker tracing")
    if not 5 <= args.minimum_gain < 100 or (args.minimum_gain != 5 and not args.calibrate_projections):
        parser.error("--minimum-gain requires calibration and a percentage from 5 through 99")
    if args.filter_regressions and not args.calibrate_projections:
        parser.error("--filter-regressions requires --calibrate-projections")
    if args.gates_only and not cache:
        parser.error("--gates-only requires a calibration or reuse cache")
    if cache:
        args.verify_projections = True
    if args.calibrate_projections:
        if cache.exists() or cache.is_symlink():
            parser.error("calibration needs a new cache directory")
        cache.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache.parent) as tmp:
            staged = Path(tmp)/"trial"
            control = profile(args, parser, None)
            report = profile(args, parser, staged)
            report["qualification"] = qualify(control, report, args.minimum_gain)
            if args.filter_regressions:
                filtered = Path(tmp)/"filtered"
                expected = shortlist(report, staged, filtered)
                if expected is not None:
                    initial = report["qualification"]
                    staged = filtered
                    report = profile(args, parser, staged, expected=expected)
                    report["screen"] = initial
                    report["qualification"] = qualify(control, report, args.minimum_gain)
                for row in report["projection_choices"]:
                    row.pop("record", None)
            if report["qualification"]["accepted"]:
                # Publish only timing records, excluding staged models and worker files.
                release = Path(tmp)/"release"
                release.mkdir()
                (staged/"kernel-timings").rename(release/"kernel-timings")
                release.rename(cache)
    else:
        report = profile(args, parser, cache)
    return report


def main():
    print(json.dumps(collect(), indent=2))


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stamp(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class DecoderArtifacts:
    """Bind a single-stream activity trace to the local package actually measured."""

    def __init__(self, folder, host):
        package = folder/"package"
        manifest = package/"muxrt_model.json"
        worker, weights = package/"worker", package/"weights.bin"
        mapping, deploy = folder/"mapping.json", folder/"deploy.json"
        self.before = {p: stamp(p) for p in (manifest, worker, weights, mapping, deploy, host)}
        desc = json.loads(manifest.read_bytes())
        self.target = target = desc["targets"]["cuda"]
        deployment = json.loads(deploy.read_bytes())
        profile = None
        if "direct_stream" in deployment:
            if __package__:
                from .prefix import stream_profile
            else:
                from prefix import stream_profile
            profile = deployment.pop("direct_stream")
            if not isinstance(profile, dict) or set(profile) != {"turns", "cpu_placement"}:
                raise ValueError("invalid direct stream profile")
            stream_profile(profile["turns"], profile["cpu_placement"])
        if (deployment != dict(models=[dict(device="gpu", path="package", prewarm=False)])
                or desc["files"] != ["weights.bin", "worker"] or target["native_worker"] != "worker"
                or type(target["max_sessions"]) is not int or target["max_sessions"] != 1
                or any(k in target for k in ("step_batch", "open_batch", "profile", "input_max_items"))
                or "length_route" in target["worker_options"]):
            raise ValueError("expected a local, single-stream decoder deployment")
        graph = target["worker_options"]["graph"]
        if graph.get("generation") != "greedy" or graph["prefix"]["fallback"] is not None:
            raise ValueError("expected an incremental greedy decoder")
        self.mapping = json.loads(mapping.read_bytes())

        def digest(value):
            return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()

        # MuxRT compares physical plans independently of batch admission.
        normalized = {k: v for k, v in target.items() if k != "max_sessions"}
        plan = dict(desc, targets=dict(desc["targets"], cuda=normalized))
        self.identity = dict(plan_sha256=digest(plan), graph_sha256=digest(graph),
                             weights_sha256=file_sha(weights), worker_sha256=file_sha(worker),
                             host_sha256=file_sha(host))
        if profile:
            self.identity["direct_stream"] = profile
        for key in ("graph_sha256", "weights_sha256"):
            if self.mapping[key] != self.identity[key]:
                raise ValueError(f"stale decoder mapping for {key}")
        self.check()

    def check(self):
        if any(stamp(path) != initial for path, initial in self.before.items()):
            raise ValueError("decoder artifacts changed during profiling")


def stream_ids(host, deploy, jobs, env):
    """Replay first-token delivery and one bounded continuation per request."""
    messages = []
    for job in jobs:
        data = job["input"]
        messages.append(dict(job, input=dict(data, max_new_tokens=1, more_generation=True)))
        messages.append(dict(sequence=0, end=True, data=dict(max_new_tokens=data["max_new_tokens"]-1)))
    output = subprocess.check_output([host, "stream", deploy, "--reuse"], text=True, env=env,
                                     input="".join(json.dumps(m)+"\n" for m in messages), timeout=120)
    packets = list(map(json.loads, output.splitlines()))
    if len(packets) != len(messages):
        raise ValueError("incomplete stream replies")
    rows = []
    for job, first, final in zip(jobs, packets[::2], packets[1::2], strict=True):
        ids = final["ok"]["token_ids"]
        if first != {"partial": {"position": len(job["input"]["token_ids"]), "token_ids": ids[:1]}}:
            raise ValueError("inconsistent first token")
        rows.append(ids)
    return rows


def profile(args, parser, cache, *, expected=None):
    repeats, decode = 4, args.decode_steps
    artifacts = DecoderArtifacts(args.package, args.host)
    target = artifacts.target
    graph = target["worker_options"]["graph"]
    if args.decode_overlap and (not graph["prefix"].get("decode_graph") or "direct_stream" not in artifacts.identity):
        parser.error("--decode-overlap requires a direct stream with decode graph replay")
    skip = graph["prefix"].get("skip_prompt_logits", False)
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
        env = dict(os.environ, MUXRT_CACHE=str(cache.resolve()) if cache else folder)
        for key in ("PYTHONPATH", "MUXRT_MEASURE_WORKER_STEPS", "CUDA_INJECTION64_PATH",
                    "AXONMILL_ACTIVITY", "AXONMILL_TRACE_COPIES", "MUXRT_GRAPH_TUNING", "MUXRT_GRAPH_TUNING_SCOPE"):
            env.pop(key, None)
        if args.gates_only:
            env["MUXRT_GRAPH_TUNING_SCOPE"] = "gates"
        reference = None
        if cache and args.calibrate_projections and expected is None:
            reference = calibrate([args.host, "run", deploy], env, jobs[0])
        if cache:
            env["MUXRT_GRAPH_TUNING"] = "reuse"
        env.pop("MUXRT_TURN_TRACE", None)
        if args.worker_turns:
            env["MUXRT_TURN_TRACE"] = str(Path(folder)/"turns")
        if args.trace_copies:
            env["AXONMILL_TRACE_COPIES"] = "1"
        env.update(CUDA_INJECTION64_PATH=str(args.collector.resolve()), AXONMILL_ACTIVITY=str(trace))
        if "direct_stream" in artifacts.identity:
            env.pop("MUXRT_CPU_PLACEMENT", None)
            ids = stream_ids(args.host, deploy, jobs, env)
        else:
            replies = subprocess.check_output([args.host, "run", deploy], text=True, env=env,
                                              input="".join(json.dumps(job)+"\n" for job in jobs), timeout=120)
            ids = [json.loads(line)["ok"]["token_ids"] for line in replies.splitlines()]
        if len(ids) != len(jobs) or len(ids[0]) != decode+1 or any(row != ids[0] for row in ids):
            raise ValueError("inconsistent generation during profiling")
        if reference is not None and ids[0] != reference:
            raise ValueError("profiling changed calibration output")
        bindings = None
        if args.verify_projections:
            isolated = dict(env, MUXRT_MEASURE_WORKER_STEPS="bindings")
            isolated.pop("MUXRT_TURN_TRACE", None)
            del isolated["CUDA_INJECTION64_PATH"], isolated["AXONMILL_ACTIVITY"]
            output = subprocess.check_output([args.host, "run", deploy], text=True, env=isolated,
                input=json.dumps(dict(jobs[0], trace=True))+"\n", timeout=120)
            row = json.loads(output)
            if row["ok"]["token_ids"] != ids[0]:
                raise ValueError("binding probe changed generation")
            phases = target["execution_plan"]["tasks"]["forward"]["phases"]
            bindings = binding_schedule(row["trace"], phases, blocks, decode, skip, graph["prefix"].get("prompt_tail"))
        maps = page_schedule(target, blocks, decode, args.verify_page_maps) if args.verify_page_maps else None
        lines = trace.read_text().splitlines()
        lines, copies = split_activity(lines) if args.trace_copies else (lines, None)
        report = summarize(lines, repeats, decode, len(blocks),
                           [(n+15)//16 for n in blocks], bindings,
                           DecodeAttention(graph, args.prompt_tokens), PrefillAttention(graph, blocks), skip_prompt_logits=skip, page_maps=maps, copies=copies,
                           decode_overlap=args.decode_overlap)
        if args.worker_turns:
            report["requested_cpu_placement"] = env.get("MUXRT_CPU_PLACEMENT", "inherit")
            markers = (Path(folder)/"turns").read_text().splitlines()
            events = sorted(parse_activity(lines))
            report["decode_gaps"] = decode_gaps(markers, events, repeats, len(blocks), decode)
            total = sum(row["total_us"] for row in report["decode_gaps"].values())
            if not math.isclose(total/repeats, report["decode"]["mean_request"]["inter_step_gap_us"]):
                raise ValueError("worker markers do not partition GPU gaps")
        if maps is not None:
            report["verified_page_maps"] = dict(mode=args.verify_page_maps, prefill=maps[:len(blocks)],
                                                decode=maps[len(blocks):])
    if cache:
        report["projection_choices"] = projection_choices(row["trace"], records=args.filter_regressions)
        if args.gates_only:
            if any(not c["kernel"].startswith(("split_gate<", "gated_projection<"))
                   for c in report["projection_choices"]):
                raise ValueError("worker did not isolate gate tuning")
            report["tuning_scope"] = "gates"
        if expected is not None:
            check_shortlist(report["projection_choices"], expected)
        elif args.calibrate_projections and any(c["status"] != "restored" for c in report["projection_choices"]):
            raise ValueError("lost timing records after calibration")
    if args.verify_projections:
        report.update(hardware=hardware(), measured_requests=repeats)
        counts = {op["multiprocessors"] for step in row["trace"]
                  for op in step["resources"]["operators"] if "multiprocessors" in op}
        if counts:
            sm, = counts
            if type(sm) is not int or sm < 1:
                raise ValueError("invalid device width")
            report["multiprocessors"] = sm
    artifacts.check()
    report["packing"] = verify_packing(report["setup"], graph, artifacts.mapping)
    report.update(prompt_tokens=args.prompt_tokens, prompt_blocks=blocks, decode_steps=decode, generated=ids[0],
                  **artifacts.identity)
    return report


if __name__ == "__main__":
    main()
