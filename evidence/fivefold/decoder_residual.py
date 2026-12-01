"""Fuse batched residual addition, RMS normalization and DeltaNet padding at ordinary widths."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl

from axonmill.package import package_hashes
from axonmill.source import digest
from .batch_prefix_parity import divergences
from .eager_prefix_capture import errors
from .exact_bank import load_worker


@triton.jit
def _transform(
    X,
    Delta,
    Gain,
    Mask,
    Sum,
    H,
    K: tl.constexpr,
    Eps: tl.constexpr,
    Add: tl.constexpr,
    Masked: tl.constexpr,
    Block: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, Block)
    off = row * K + col
    x = tl.load(X + off, col < K, 0).to(tl.float32)
    if Add:
        delta = tl.load(Delta + off, col < K, 0).to(tl.float32)
        summed = (x + delta).to(tl.bfloat16)
        tl.store(Sum + off, summed, col < K)
        x = summed.to(tl.float32)
    scale = tl.load(Gain + col, col < K, 0)
    inv = tl.rsqrt(tl.sum(x * x, 0) / K + Eps)
    value = (x * inv * scale).to(tl.bfloat16)
    if Masked:
        value = value * tl.load(Mask + row).to(tl.float32)
    tl.store(H + off, value, col < K)


def lower(worker):
    model = worker.model
    body = model.model.language_model
    if not any(b["module"] == "norm" and b.get("fuse_reduction") for b in worker.recipe["bindings"]):
        raise ValueError("the residual reference must use fused RMS reduction")
    context = {"enabled": False, "calls": 0}

    def wrap(layer):
        original = layer.forward
        gains = [
            (1 + norm.weight.detach().float()).contiguous()
            for norm in (layer.input_layernorm, layer.post_attention_layernorm)
        ]

        def transform(x, stage, delta=None, mask=None):
            h = torch.empty_like(x)
            summed = torch.empty_like(x) if delta is not None else x
            norm = layer.post_attention_layernorm if stage else layer.input_layernorm
            k = x.size(-1)
            _transform[(x.numel() // k,)](
                x,
                delta if delta is not None else x,
                gains[stage],
                mask if mask is not None else x,
                summed,
                h,
                k,
                norm.eps,
                delta is not None,
                mask is not None,
                triton.next_power_of_2(k),
                enable_fp_fusion=False,
            )
            return summed, h

        def forward(
            hidden_states,
            position_embeddings,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            **kwargs,
        ):
            x = hidden_states
            if (
                not context["enabled"]
                or x.dtype != torch.bfloat16
                or not x.is_contiguous()
                or x.size(0) != 4
                or x.size(1) < 64
                or set(kwargs) - {"use_cache"}
                or (
                    layer.layer_type == "linear_attention"
                    and attention_mask is not None
                    and (attention_mask.shape != x.shape[:2] or not attention_mask.is_contiguous())
                )
            ):
                return original(
                    x,
                    position_embeddings,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    **kwargs,
                )
            context["calls"] += 1
            if layer.layer_type == "linear_attention":
                _, h = transform(x, 0, mask=attention_mask)
                delta = layer.linear_attn(hidden_states=h, cache_params=past_key_values, attention_mask=None)
            else:
                h = layer.input_layernorm(x)
                delta, _ = layer.self_attn(
                    hidden_states=h,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    **kwargs,
                )
            summed, h = transform(x, 1, delta=delta.contiguous())
            return summed + layer.mlp(h)

        return forward

    for layer in body.layers[:-1]:
        layer.forward = wrap(layer)
    return context


@torch.inference_mode()
def study(run, candidate):
    package = run / "packages" / candidate
    worker = load_worker(package, "residual_study")
    toggle = lower(worker)
    cases = {}
    for split in ("search", "confirm"):
        for length in ("short", "long"):
            panel = run / "panels" / f"{split}-{length}.jsonl"
            rows = list(map(json.loads, panel.read_text().splitlines()))[:4]
            payload = dict(input_ids=[r["input_ids"] for r in rows], output_tokens=9)
            state = worker.open("rsi-generate", payload)
            outputs = []
            before = toggle["calls"]
            for enabled in (False, True):
                toggle["enabled"] = enabled
                outputs.append(
                    worker.model(
                        input_ids=state.ids, attention_mask=state.mask, use_cache=True, **worker.last_logits
                    )
                )
            if toggle["calls"] - before != len(worker.model.model.language_model.layers) - 1:
                raise ValueError("the fused path did not cover all nonterminal blocks")
            reference, candidate = outputs
            relative = errors(reference.past_key_values, candidate.past_key_values)
            kl = [divergences(reference.logits, candidate.logits)]
            mask = state.mask
            for _ in range(8):
                token = reference.logits[:, -1].argmax(-1, keepdim=True)
                mask = torch.cat((mask, torch.ones_like(mask[:, :1])), 1)
                reference, candidate = (
                    worker.model(
                        input_ids=token,
                        attention_mask=mask,
                        past_key_values=r.past_key_values,
                        use_cache=True,
                        **worker.last_logits,
                    )
                    for r in (reference, candidate)
                )
                kl.append(divergences(reference.logits, candidate.logits))
            times = {"parent": [], "fused": []}
            for i in range(13):
                for role in times if i % 2 == 0 else reversed(times):
                    toggle["enabled"] = role == "fused"
                    fresh = worker.open("rsi-generate", payload)
                    worker.step(fresh)
                    if i >= 4:
                        times[role].append(fresh.prefill * 1000)
            ratio = median(times["parent"]) / median(times["fused"])
            print(split, length, ratio, relative, max(map(max, kl)), flush=True)
            cases[f"{split}-{length}"] = dict(
                ms=times,
                ratio=ratio,
                cache_relative=relative,
                kl=kl,
                panel=digest(panel),
                ids=[r["id"] for r in rows],
                lengths=state.lengths,
            )
    return dict(package=package_hashes(package), cases=cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("candidate")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(study(a.run, a.candidate), indent=2, allow_nan=False) + "\n")
