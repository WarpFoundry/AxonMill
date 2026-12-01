"""Measure parallel two-segment DeltaNet with an explicit affine boundary transfer."""

import argparse
from itertools import accumulate
import json
from pathlib import Path

import torch
from flashinfer.gdn_prefill import chunk_gated_delta_rule

from axonmill.package import package_hashes
from axonmill.source import digest
from .exact_bank import load_worker
from .windowed_recurrence import capture, compare, launch_plan, timed


def parallel_plan(operands, batch, length, split):
    q, k, v, gate, beta = operands
    heads, dim = v.shape[1:]
    suffix = length - split
    # Add one homogeneous suffix sequence per lane. Its initial state is I and its
    # values are zero, so its outputs and last state describe boundary propagation.
    spans = [n for _ in range(batch) for n in (split, suffix)] + [suffix] * batch
    offsets = torch.tensor([0, *accumulate(spans)], device=q.device, dtype=torch.int32)
    initial = gate.new_zeros((3 * batch, heads, dim, dim))
    initial[2 * batch:] = torch.eye(dim, device=q.device)
    total = len(q) + batch * suffix
    inputs = [a.new_empty((total, *a.shape[1:])) for a in operands]
    inputs[2][len(v):].zero_()
    out = v.new_empty((total, heads, dim))
    state = torch.empty_like(initial)

    def run():
        for i, (src, dest) in enumerate(zip(operands, inputs, strict=True)):
            dest[:len(q)].copy_(src)
            if i != 2:
                dest[len(q):].view(batch, suffix, *src.shape[1:]).copy_(
                    src.view(batch, length, *src.shape[1:])[:, split:])
        chunk_gated_delta_rule(*inputs[:3], g=inputs[3], beta=inputs[4],
                               cu_seqlens=offsets, initial_state=initial, output=out,
                               output_state=state, output_final_state=True,
                               gate_domain="log", backend="flashinfer",
                               max_seqlen=max(split, suffix), use_cp=False)
        first = state[:2 * batch:2]
        transfer = state[2 * batch:]
        # FlashInfer stores each state as [value, key]. The homogeneous final
        # state therefore multiplies on the right of the actual prefix state.
        final = state[1:2 * batch:2] + first @ transfer
        rows = out[:len(q)].view(batch, length, heads, dim)
        response = out[len(q):].view(batch, suffix, heads, dim).transpose(1, 2)
        correction = response.float() @ first.transpose(-2, -1)
        corrected = rows.clone()
        corrected[:, split:] = rows[:, split:] + correction.transpose(1, 2)
        return corrected.flatten(0, 1), final

    return run


@torch.inference_mode()
def measure(package, panels):
    torch.backends.cuda.matmul.allow_tf32 = True
    worker = load_worker(package, "affine")
    indices = [i for i, layer in enumerate(worker.model.model.language_model.layers)
               if hasattr(layer, "linear_attn")]
    selected = [indices[0], indices[len(indices) // 2], indices[-1]]
    cases = []
    for name in ("short", "long"):
        panel = panels / f"search-{name}.jsonl"
        rows = [json.loads(s) for s in panel.read_text().splitlines()[:4]]
        for batch in (1, 4):
            req = worker.open("rsi-generate", dict(input_ids=[r["input_ids"] for r in rows[:batch]],
                                                   output_tokens=1))
            length = req.ids.size(1)
            split = ((length + 127) // 128) * 64
            for i, x in capture(worker, req.ids, req.mask, selected).items():
                ref, serial = timed(launch_plan(x, batch, length, length, 0))
                split_ref, reset = timed(launch_plan(x, batch, length, split, 0))
                pair, parallel = timed(parallel_plan(x, batch, length, split))
                case = dict(panel=name, batch=batch, length=length, split=split, layer=i,
                            ids=[r["id"] for r in rows[:batch]], panel_sha256=digest(panel),
                            serial_ms=serial, affine_ms=parallel, reset_ms=reset,
                            affine_output=compare(pair[0], ref[0]), affine_state=compare(pair[1], ref[1]),
                            reset_output=compare(split_ref[0], ref[0]), reset_state=compare(split_ref[1], ref[1]))
                cases.append(case)
                print(name, batch, i, serial / parallel, case["affine_output"], case["affine_state"], flush=True)
    return dict(package=package_hashes(package), device=torch.cuda.get_device_name(), cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("package", "panels", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(measure(args.package, args.panels), indent=2, allow_nan=False) + "\n")
