"""Compare fused head normalization, partial RoPE and KV export on actual prefill projections."""

import argparse
import json
from pathlib import Path

import torch
import triton
import triton.language as tl

from axonmill.package import package_hashes
from axonmill.source import digest
from .exact_bank import load_worker
from .prefill_products import milliseconds


@triton.jit
def _prepare(Pair, K, V, QGain, KGain, Cos, Sin, Q, Keys, Values,
             T: tl.constexpr, H: tl.constexpr, KV: tl.constexpr, D: tl.constexpr,
             Rotary: tl.constexpr, RopeStride: tl.constexpr, QEps: tl.constexpr,
             KEps: tl.constexpr, BT: tl.constexpr):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    h = tl.program_id(1)
    b = tl.program_id(2)
    d = tl.arange(0, D)
    row = b * T + t
    if h < H:
        pos = (row * H + h) * (2 * D)
        x = tl.load(Pair + pos[:, None] + d[None, :], t[:, None] < T, 0).to(tl.float32)
        gain = tl.load(QGain + d)
        inv = tl.rsqrt(tl.sum(x * x, 1) / D + QEps)
    else:
        pos = (row * KV + h - H) * D
        x = tl.load(K + pos[:, None] + d[None, :], t[:, None] < T, 0).to(tl.float32)
        gain = tl.load(KGain + d)
        inv = tl.rsqrt(tl.sum(x * x, 1) / D + KEps)
    norm = (x * inv[:, None] * gain[None, :]).to(tl.bfloat16).to(tl.float32)
    swap = tl.broadcast_to(((d + Rotary // 2) % Rotary)[None, :], (BT, D))
    partner = tl.gather(norm, swap, 1)
    addr = b * RopeStride + t[:, None] * Rotary + d[None, :]
    valid = (t[:, None] < T) & (d[None, :] < Rotary)
    cos = tl.load(Cos + addr, valid, 0).to(tl.float32)
    sin = tl.load(Sin + addr, valid, 0).to(tl.float32)
    first = (norm * cos).to(tl.bfloat16).to(tl.float32)
    second = (tl.where(d[None, :] < Rotary // 2, -partner, partner) * sin).to(tl.bfloat16).to(tl.float32)
    rotated = tl.where(d[None, :] < Rotary, first + second, norm)
    if h < H:
        dst = ((b * H + h) * T + t[:, None]) * D + d[None, :]
        tl.store(Q + dst, rotated, t[:, None] < T)
    else:
        dst = ((b * KV + h - H) * T + t[:, None]) * D + d[None, :]
        v = tl.load(V + pos[:, None] + d[None, :], t[:, None] < T, 0)
        tl.store(Keys + dst, rotated, t[:, None] < T)
        tl.store(Values + dst, v, t[:, None] < T)


def operands(worker, layer, rows):
    data = []
    class Captured(Exception):
        pass
    def take(module, args, kwargs):
        hidden = kwargs.get("hidden_states", args[0] if args else None)
        data.extend(layer.grouped_decode_inputs(hidden))
        data.extend(kwargs["position_embeddings"])
        raise Captured
    h = layer.register_forward_pre_hook(take, with_kwargs=True)
    try:
        inputs = worker.open("rsi-generate", dict(input_ids=[r["input_ids"] for r in rows], output_tokens=1))
        worker.model.base_model(input_ids=inputs.ids, attention_mask=inputs.mask, use_cache=False)
    except Captured:
        return [x.contiguous() for x in data]
    finally:
        h.remove()
    raise ValueError("full-attention layer did not run")


def timed(fn):
    fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        values = fn()
    return milliseconds(graph.replay), values


def compare(layer, pair, k, v, cos, sin):
    b, length, _ = pair.shape
    dim = layer.head_dim
    heads, kv = pair.size(-1) // (2 * dim), k.size(-1) // dim
    rot = cos.size(-1)
    if (dim != triton.next_power_of_2(dim) or rot % 2 or rot > dim
            or cos.shape != sin.shape or cos.shape[:2] not in ((b, length), (1, length))):
        raise ValueError("unsupported RoPE and head layout")
    qgain, kgain = (1 + n.weight.detach().float() for n in (layer.q_norm, layer.k_norm))
    rotate = type(layer).forward.__globals__["apply_rotary_pos_emb"]
    q_out = pair.new_empty(b, heads, length, dim)
    k_out = pair.new_empty(b, kv, length, dim)
    v_out = torch.empty_like(k_out)

    def parent():
        qn = layer.q_norm(pair.view(b, length, heads, 2 * dim)[..., :dim].contiguous()).transpose(1, 2)
        kn = layer.k_norm(k.view(b, length, kv, dim)).transpose(1, 2)
        qrot, krot = rotate(qn, kn, cos, sin)
        k_out.copy_(krot)
        v_out.copy_(v.view(b, length, kv, dim).transpose(1, 2))
        return qrot, k_out, v_out

    ref = [x.clone() for x in parent()]
    base = [timed(parent)[0]]
    trials = []
    for tile in (1, 2, 4, 8):
        for warps in (4, 8):
            def call():
                _prepare[(triton.cdiv(length, tile), heads + kv, b)](
                    pair, k, v, qgain, kgain, cos, sin, q_out, k_out, v_out,
                    length, heads, kv, dim, rot, cos.stride(0) if cos.size(0) > 1 else 0,
                    layer.q_norm.eps, layer.k_norm.eps, tile, num_warps=warps, enable_fp_fusion=False)
                return q_out, k_out, v_out
            ms, values = timed(call)
            mismatch = [int((y != x).sum()) for x, y in zip(ref, values, strict=True)]
            trials.append(dict(rows=tile, warps=warps, ms=ms, mismatches=mismatch))
    base.append(timed(parent)[0])
    return dict(length=length, batch=b, q_heads=heads, kv_heads=kv, dim=dim, rotary=rot,
                baseline_ms=base, trials=trials)


@torch.inference_mode()
def study(run, package):
    worker = load_worker(package, "prefill_rotary")
    layers = [(n,m) for n,m in worker.model.named_modules()
              if hasattr(m, "q_norm") and hasattr(m, "grouped_decode_inputs")]
    results = {}
    for bucket in ("short", "long"):
        panel = run / "panels" / f"search-{bucket}.jsonl"
        rows = list(map(json.loads, panel.read_text().splitlines()[:4]))
        for b in (1, 4):
            for name, layer in (layers[0], layers[-1]):
                result = compare(layer, *operands(worker, layer, rows[:b]))
                result.update(panel_sha256=digest(panel), ids=[row["id"] for row in rows[:b]])
                results[f"{bucket}/b{b}/{name}"] = result
                print(bucket, b, name, result["baseline_ms"], result["trials"], flush=True)
    return dict(package=package_hashes(package), device=torch.cuda.get_device_name(), cases=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "package", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(study(a.run,a.package), indent=2, allow_nan=False) + "\n")
