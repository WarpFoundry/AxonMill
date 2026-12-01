"""Locate the first divergence introduced by extra leading rows in a decoder bucket."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .batch_prefix_parity import divergences
from .exact_bank import load_worker


@torch.inference_mode()
def study(run, recipe):
    worker = load_worker(run / "packages" / recipe, "padding_origin")
    model = worker.model
    body = model.model.language_model
    data = run / "panels/confirm-short.jsonl"
    rows = [r["input_ids"] for r in map(json.loads, data.read_text().splitlines())][:4]
    state = worker.open("rsi-generate", dict(input_ids=rows, output_tokens=9))
    marks = {}

    def observe(key):
        def save(mod, args, result):
            marks[key] = result.detach().clone()

        return save

    hooks = [layer.register_forward_hook(observe(str(i))) for i, layer in enumerate(body.layers)]
    first = body.layers[0].linear_attn

    def record(fn, keys):
        def wrapped(*a, **kw):
            result = fn(*a, **kw)
            for key, obj in zip(keys, result if isinstance(result, tuple) else (result,), strict=True):
                marks[key] = obj.detach().clone()
            return result

        return wrapped

    for member, keys in (
        ("prefill_input_pair", ["qkv", "gate"]),
        ("prefill_gates", ["beta", "g"]),
        ("normalized_qkv_prefill", ["q", "k", "v"]),
        ("chunk_gated_delta_rule", ["rec_out", "rec_state"]),
        ("prefill_output", ["proj"]),
    ):
        setattr(first, member, record(getattr(first, member), keys))

    def run(ids, mask, shift):
        def rotary(mod, args, result):
            if shift:
                return tuple(torch.cat((v[:, :shift], v[:, :-shift]), dim=1) for v in result)
            return result

        h = body.rotary_emb.register_forward_hook(rotary)
        try:
            out = model(input_ids=ids, attention_mask=mask, use_cache=True, **worker.last_logits)
            return out.logits, dict(marks)
        finally:
            h.remove()

    logits, values = run(state.ids, state.mask, 0)
    results = {}
    for shift in (1, 2, 3, 11, 16, 32, 64):
        other, padded = run(
            F.pad(state.ids, (shift, 0), value=worker.tokenizer.pad_token_id),
            F.pad(state.mask, (shift, 0)),
            shift,
        )
        relative = {}
        for key, x in values.items():
            y = padded[key]
            if y.shape != x.shape:
                (seq,) = [i for i in range(y.ndim) if y.shape[i] != x.shape[i]]
                y = y.narrow(seq, y.size(seq) - x.size(seq), x.size(seq))
            relative[key] = ((x.float() - y.float()).norm() / x.float().norm().clamp_min(1.0e-9)).item()
        results[shift] = dict(kl=divergences(logits, other), relative=relative)
        print(
            shift,
            {
                k: round(v, 5)
                for k, v in relative.items()
                if k in ("qkv", "gate", "q", "rec_out", "0", "3", "23")
            },
            flush=True,
        )
    for h in hooks:
        h.remove()
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("candidate")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(study(args.run, args.candidate), indent=2) + "\n")
