"""Measure local BF16 differences by injecting each observed block operand."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import torch
from torch.nn import functional as F
from safetensors.torch import load_file

from .artifacts import sha
from .hybrid_export import delta_filter, gated_gqa, unit_rms
from .hybrid_plan import require
from .node_error import read_tensor
from .tail_policy import BLOCK_TAILS


def _peek(stream):
    pos = stream.tell()
    header = stream.read(24)
    stream.seek(pos)
    require(len(header) == 24, "missing operand header")
    return struct.unpack("<QQQ", header)


def rows_at(stream, width):
    role, rows, cols = _peek(stream)
    require(role == 1 and 0 < rows <= 8192 and cols == width, "bad residual")
    return rows


def block_weights(block, weights):
    """Resolve tensor bindings separately from the lowering options."""
    require(block["kind"] in ("delta", "gqa"), "unknown mixer")
    require("rounding" not in block or block["rounding"] == "graph", "invalid rounding")
    require(block.get("prefill_tail", "scalar") in BLOCK_TAILS,
            "invalid block tail")
    return {role: weights[key] for role, key in block.items()
            if role not in ("kind", "prefill_tail", "rounding")}


def live_rows(stream, block, rows, final):
    """Read the first trimmed operand without shortening the input or KV history."""
    if not final:
        return rows
    role, recorded, _ = _peek(stream)
    expected = (rows - 1) % 16 + 1
    # Delta first trims its gated output. GQA trims Q, or the attention
    # output in legacy traces that omitted the pre-rotation projections.
    require(role in ((7,) if block["kind"] == "delta" else (15, 8)), "unexpected final operand")
    mode = block.get("prefill_tail", "scalar")
    single = expected < 16 and mode in ("scalar", "mixer-matrix") and role in (7, 15)
    require(recorded == expected or (single and recorded == 1), "invalid final row count")
    return recorded


def compare(actual, expected):
    require(actual.shape == expected.shape and actual.dtype == expected.dtype, "incompatible output")
    delta = (actual.float() - expected.float()).abs()
    require(bool(delta.isfinite().all()), "nonfinite operand")
    return [int(delta.count_nonzero()), actual.numel(), float(delta.max())]


def attention_operands(stream, projected, live, measure):
    """Replay projections separately when the trace includes pre-rotation Q/K/V."""
    pos = stream.tell()
    header = stream.read(8)
    stream.seek(pos)
    if header == struct.pack("<Q", 8):
        return None  # Legacy trace starts with the attention output.
    query, key, value = projected
    require(0 < live <= len(query), "invalid live query count")
    actual = []
    for role, name, expected in ((15, "query", query[-live:]), (16, "key", key), (17, "value", value)):
        observed = read_tensor(stream, role, *expected.shape).to(expected.device)
        measure(name, observed, expected)
        actual.append(observed)
    # Earlier queries are dead in the terminal block. Keep the full row
    # count for position indices and matrix shapes. Only the tail is scored.
    if live < len(query):
        actual[0] = torch.cat((query[:-live], actual[0]))
    return actual


def controls(stream, rows, channels):
    paired = rows >= 16 and channels % 16 == 0
    packed = read_tensor(stream, 4 if paired else 5, rows, 2 * channels)
    if not paired:
        packed = packed.view(2, rows, channels).transpose(0, 1).reshape(rows, -1)
    return packed


@torch.no_grad()
def replay(stream, plan, weights, suffix=None):
    dims = plan["dimensions"]
    hidden, eps = dims["hidden_size"], dims["rms_norm_eps"]
    n = rows_at(stream, hidden)
    require(n <= dims["max_position_embeddings"], "prompt exceeds capacity")
    layers, summary, suffixes = [], {}, []
    embedding = weights[plan["embedding"]]

    def read(role, cols, rows=n):
        return read_tensor(stream, role, rows, cols).to(embedding.device)

    def measure(name, actual, expected):
        diff, size, maximum = compare(actual, expected)
        local[name] = [diff, size, maximum]
        a, b, c = summary.get(name, (0, 0, 0))
        summary[name] = [a + diff, b + size, max(c, maximum)]
        return actual

    require(bool(plan["blocks"]), "empty decoder")
    for i, block in enumerate(plan["blocks"]):
        local = {}
        layers.append(local)
        w = block_weights(block, weights)
        final = i == len(plan["blocks"]) - 1
        residual = read(1, hidden)
        if suffix is not None:
            suffixes.append(dict(from_input=suffix(block["input"], residual)))
        if i:
            measure("residual", residual, previous)
        unit = measure("input_norm", read(2, hidden), unit_rms(residual, w["input"], eps))
        if block["kind"] == "delta":
            packed = measure("qkv", read(3, len(w["qkv"])), F.linear(unit, w["qkv"]))
            pair = controls(stream, n, len(w["a"])).to(unit.device)
            measure("controls", pair, torch.cat([F.linear(unit, w[k]) for k in ("a", "b")], 1))
            z = measure("z", read(6, len(w["z"])), F.linear(unit, w["z"]))
            ref = delta_filter(packed, z, *pair.chunk(2, 1), w["filter"], w["bias"],
                               w["rate"], w["scale"], dims["linear_key_head_dim"], eps)
            live = live_rows(stream, block, n, final)
            mix = measure("delta_filter", read(7, z.size(1), live), ref[-live:])
            proj = w["out"]
        else:
            require(block["kind"] == "gqa", "unknown mixer")
            rope = dims["rope_parameters"]
            span = int(dims["head_dim"] * rope["partial_rotary_factor"])
            projected = [F.linear(unit, w[k]) for k in ("q", "k", "v")]
            live = live_rows(stream, block, n, final)
            native = attention_operands(stream, projected, live, measure)
            args = (w["qn"], w["kn"], span, rope["rope_theta"], eps)
            ref = gated_gqa(*projected, *args)
            mix = measure("gqa_with_projections", read(8, ref.size(1), live), ref[-live:])
            if native is not None:
                isolated = gated_gqa(*native, *args)[-live:]
                measure("gqa", mix, isolated)
                measure("gqa_projection_effect", isolated, ref[-live:])
            proj = w["o"]
        output = measure("output", read(9, hidden, live), F.linear(mix, proj))
        added = residual[-live:] + output
        if suffix is not None and live == n:
            suffixes[-1]["from_post"] = suffix(block["post"], added)
        post = measure("post_norm", read(10, hidden, live), unit_rms(added, w["post"], eps))
        ref = F.silu(F.linear(post, w["gate"])) * F.linear(post, w["up"])
        act = measure("mlp_with_projections", read(11, ref.size(1), live), ref)
        down = measure("down", read(12, hidden, live), F.linear(act, w["down"]))
        previous = added + down
    unit = measure("final_norm", read(13, hidden, 1), unit_rms(previous[-1:], weights[plan["norm"]], eps))
    logits = measure("head", read(14, len(embedding), 1), F.linear(unit, embedding))
    require(not stream.read(1), "trailing records")
    result = dict(rows=n, selected=int(logits.argmax()), layers=layers, summary=summary)
    if suffix is not None:
        result["suffixes"] = suffixes
    return result


@torch.no_grad()
def replay_sequence(stream, plan, weights, suffix, steps):
    """Join a contiguous greedy history and replay each block at the final step."""
    dims = plan["dimensions"]
    limit = dims["max_position_embeddings"]
    hidden = dims["hidden_size"]
    embedding = weights[plan["embedding"]]
    require(suffix is not None and 0 < steps <= limit, "expected a program and valid step count")
    segments, selected = [], []
    layers = [[] for _ in plan["blocks"]]
    offset = 0
    while len(selected) < steps:
        header = stream.read(24)
        require(len(header) == 24, "missing residual segment")
        start, rows, produces = struct.unpack("<QQQ", header)
        require(start == offset and 0 < rows <= limit - offset and produces in (0, 1),
                "invalid residual segment")
        require(not selected or (rows == 1 and produces), "invalid decode segment")
        for parts in layers:
            parts.append(read_tensor(stream, 1, rows, hidden))
        if selected:
            require(torch.equal(layers[0][-1][0], embedding[selected[-1]].cpu()),
                    "decode input does not match greedy history")
        segments.append(rows)
        offset += rows
        if produces:
            logits = read_tensor(stream, 14, 1, len(embedding))
            require(bool(logits.isfinite().all()), "nonfinite recorded logits")
            selected.append(int(logits.argmax()))
    require(not stream.read(1), "trailing residual segments")
    cuts, digests = [], []
    for block, parts in zip(plan["blocks"], layers):
        residual = torch.cat(parts)
        require(bool(residual.isfinite().all()), "nonfinite residual")
        digests.append(hashlib.sha256(residual.view(torch.uint8).numpy()).hexdigest())
        cuts.append(suffix(block["input"], residual.to(embedding.device)))
    return dict(rows=offset, segments=segments, selected=selected, suffixes=cuts,
                residual_sha256=digests, logits_sha256=hashlib.sha256(logits.view(torch.uint8).numpy()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--program", type=Path, help="trusted matching Torch Export for residual replay")
    parser.add_argument("--sequence-steps", type=int, help="expected greedy outputs in each residual trace")
    parser.add_argument("--allow-bf16-reduction", action="store_true",
                        help="allow reduced precision in reference BF16 matrix reductions")
    args = parser.parse_args()
    if args.sequence_steps is not None and (not args.program or args.sequence_steps < 1):
        parser.error("--sequence-steps requires a positive count and --program")
    config = args.checkpoint / "config.json"
    storage = args.checkpoint / "model.safetensors"
    plan = json.loads(config.read_text())
    require(plan["model_type"] == "muxrt_blocks_v1", "unsupported plan")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = args.allow_bf16_reduction
    weights = load_file(storage, device="cuda:0")
    suffix = None
    if args.program:
        from .residual_replay import ResidualReplay
        suffix = ResidualReplay(torch.export.load(args.program), plan, weights)
    runs = []
    for path in args.traces:
        with path.open("rb") as stream:
            if args.sequence_steps is None:
                result = replay(stream, plan, weights, suffix)
            else:
                result = replay_sequence(stream, plan, weights, suffix, args.sequence_steps)
            runs.append(dict(trace_sha256=sha(path), **result))
    report = dict(config_sha256=sha(config), weights_sha256=sha(storage),
                  allow_bf16_reduced_precision_reduction=args.allow_bf16_reduction,
                  fields=["different", "elements", "max_absolute"], runs=runs)
    if args.program:
        report["program_sha256"] = sha(args.program)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
