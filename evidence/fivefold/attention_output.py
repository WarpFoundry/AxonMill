"""Measure sigmoid gating and FP8 packing on native dense and packed attention outputs."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch
import triton
from torch.nn import functional as F

from axonmill.package import package_hashes
from axonmill.runtime.attention_output import _gate, _pack_heads
from axonmill.runtime.fp8 import _encode
from axonmill.runtime.varlen_attention import left_padding
from axonmill.source import digest
from .exact_bank import load_worker
from .prefill_rotary import operands, timed


def packed_heads(q, k, v, indices):
    batch, h, length, dim = q.shape
    kv = k.size(1)
    if not all(x.is_contiguous() for x in (q, k, v)) or len(indices) == 0:
        raise ValueError("expected head-major cache and query inputs")

    def original():
        return tuple(x.transpose(1, 2).reshape(batch * length, x.size(1), dim).index_select(0, indices)
                     for x in (q, k, v))

    truth = original()
    outputs = [torch.empty_like(x) for x in truth]
    reference = [timed(original)[0]]
    trials = []
    for br, warps in ((1, 4), (4, 4), (8, 4), (16, 8)):
        def call():
            _pack_heads[(triton.cdiv(len(indices), br), h + kv)](
                q, k, v, indices, *outputs, length, len(indices), h, kv, dim, br, num_warps=warps)
            return outputs
        ms, values = timed(call)
        trials.append(dict(rows=br, warps=warps, ms=ms,
                           mismatches=[int((x != y).sum()) for x, y in zip(values, truth, strict=True)]))
    reference.append(timed(original)[0])
    return truth, dict(reference_ms=reference, trials=trials)


def attention(layer, inputs, projections):
    pair, k, v, cos, sin = projections
    q, k, v = layer.prefill_rotary.eager(pair, k, v, (cos, sin))
    if inputs.mask is None:
        layout = None
    else:
        layout = left_padding(inputs.mask)
    if layout is None or layout[1] is None:
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=layer.scaling,
                                           enable_gqa=q.size(1) != k.size(1))
        return y.transpose(1, 2), None, None, None
    (batch, width), indices, offsets, longest = layout

    packed, timing = packed_heads(q, k, v, indices)
    y, *_ = torch.ops.aten._flash_attention_forward.default(
        *packed, offsets, offsets, longest, longest, 0., True, False, scale=layer.scaling)
    inverse = indices.new_full((batch * width,), -1, dtype=torch.int32)
    inverse[indices] = torch.arange(len(indices), device=y.device, dtype=torch.int32)
    return y, indices, inverse, timing


def compare(pair, y, indices, inverse, dim):
    batch, length, double = pair.shape
    rows, width = batch * length, double // 2
    heads = width // dim
    padded = triton.cdiv(rows, 16) * 16
    codes = torch.empty((padded, width), device=pair.device, dtype=torch.uint8)
    if y.stride(-1) != 1 or not pair.is_contiguous():
        raise ValueError("expected contiguous head channels in the deployed outputs")
    packed = indices is not None
    bs, ts, hs = (0, *y.stride()[:2]) if packed else y.stride()[:3]

    gate_view = pair.view(rows, heads, 2 * dim)[:, :, dim:]

    def reference():
        output = y
        if packed:
            output = y.new_zeros((rows, heads, dim)).index_copy_(0, indices, y)
        gate = gate_view.reshape(rows, width)
        gated = output.reshape(rows, width).contiguous() * gate.sigmoid()
        _encode[(triton.cdiv(codes.numel(), 512),)](gated, codes, rows * width, codes.numel(), 512)
        return codes

    truth = reference().clone()
    baseline = [timed(reference)[0]]
    results = []
    for tile in [(1, 512, 4), (2, 512, 4), (4, 256, 4), (4, 512, 8), (8, 256, 8)]:
        br, bc, warps = tile

        def call():
            _gate[(triton.cdiv(padded, br), triton.cdiv(width, bc))](
                y, gate_view, inverse if packed else gate_view, codes, length, rows, heads, dim, bs, ts, hs,
                packed, br, bc, num_warps=warps, enable_fp_fusion=False)
            return codes

        ms, actual = timed(call)
        results.append(dict(tile=tile, ms=ms, mismatches=int((actual != truth).sum())))
    baseline.append(timed(reference)[0])
    return dict(reference_ms=baseline, trials=results, packed=packed, batch=batch, length=length,
                actual_rows=len(y) if packed else rows, output_stride=y.stride(), width=width,
                timing_scope="gating and encoding, including packed scatter; layout built once per request")


def gate_sweep():
    # Exercise both signs, BF16 subnormals and sigmoid saturation before encoding.
    gates = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    gates = gates[gates.isfinite()]
    width, dim = 2048, 256
    rows = triton.cdiv(len(gates), width)
    pair = gates.new_zeros((1, rows, width * 2))
    gate_view = pair.view(rows, width // dim, 2 * dim)[..., dim:]
    gate_view.copy_(F.pad(gates, (0, rows * width - len(gates))).view_as(gate_view))
    y = torch.empty_like(gate_view, memory_format=torch.contiguous_format).view(1, rows, width // dim, dim)
    checks = {}
    for val in (0., -0.125, 1., 111.5, -113., 8192.):
        y.fill_(val)
        reference = ((gate_view.sigmoid() * y.view_as(gate_view)).float() * 4.)
        ref = reference.clamp(-448., 448.).to(torch.float8_e4m3fn).view(torch.uint8).reshape(rows, width)
        actual = torch.empty((triton.cdiv(rows, 16) * 16, width), device=y.device, dtype=torch.uint8)
        _gate[(triton.cdiv(len(actual), 4), width // 256)](
            y, gate_view, gate_view, actual, rows, rows, width // dim, dim, *y.stride()[:3],
            False, 4, 256, num_warps=4, enable_fp_fusion=False)
        checks[str(val)] = int((actual[:rows] != ref).sum())
    return dict(finite_bf16_values=len(gates), output_byte_mismatches=checks)


@torch.inference_mode()
def study(run, package):
    worker = load_worker(package, "attention_output")
    layers = [(name, layer) for name, layer in worker.model.named_modules() if hasattr(layer, "prefill_rotary")]
    cases = {}
    for bucket in ("short", "long"):
        panel = run / "panels" / f"search-{bucket}.jsonl"
        rows = list(map(json.loads, panel.read_text().splitlines()))[:4]
        for b in (1, 4):
            samples = rows[:b]
            batches = [samples]
            if bucket == "short":
                batches.append([{**row, "input_ids": row["input_ids"][:256 - i*3]}
                                for i, row in enumerate(samples)])
            if b == 4 and len({len(s["input_ids"]) for s in samples}) == 1:
                batches.append([{**s, "input_ids": s["input_ids"][:len(s["input_ids"])-i*3]}
                                for i, s in enumerate(samples)])
            for group, records in enumerate(batches):
                inputs = worker.open("rsi-generate", dict(input_ids=[r["input_ids"] for r in records],
                                                         output_tokens=1))
                for name, layer in (layers[0], layers[-1]):
                    projections = operands(worker, layer, records)
                    y, indices, inverse, packing = attention(layer, inputs, projections)
                    result = compare(projections[0], y, indices, inverse, layer.head_dim)
                    result.update(ids=[r["id"] for r in records], lengths=inputs.lengths, panel=digest(panel))
                    if packing is not None:
                        result["input_pack"] = packing
                    key = f"{bucket}/b{b}/{group}/{name}"
                    cases[key] = result
                    print(key, result["packed"], mean(result["reference_ms"]), result["trials"], flush=True)
    return dict(packages=package_hashes(package), device=torch.cuda.get_device_name(),
                sigmoid_sweep=gate_sweep(), cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "package", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(study(args.run, args.package), indent=2, allow_nan=False) + "\n")
