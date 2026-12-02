"""Measure two SM120 recurrence tilings on captured normalized model inputs and final states."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import flashinfer
import torch
from flashinfer.experimental.gdn_sm120_cute._api import build_plan, chunk_gated_delta_rule
from flashinfer.gdn_prefill import chunk_gated_delta_rule as deployed

from axonmill.package import package_hashes
from axonmill.source import digest
from .exact_bank import load_worker
from .gdn_parallel import errors
from .prefill_products import milliseconds


def operands(worker, layer, rows):
    inputs = worker.open("rsi-generate", dict(input_ids=[r["input_ids"] for r in rows], output_tokens=9))
    values = []

    class Captured(Exception):
        pass

    def capture(q, k, v, *, g, beta, initial_state, output_final_state, use_qk_l2norm_in_kernel):
        if use_qk_l2norm_in_kernel or initial_state is not None or output_final_state:
            raise ValueError("expected normalized Q/K from an uncached model prefill")
        values.extend(x.contiguous() for x in (q, k, v, g.float(), beta.float()))
        raise Captured

    with patch.object(layer, "chunk_gated_delta_rule", capture):
        try:
            worker.model.base_model(input_ids=inputs.ids, attention_mask=inputs.mask, use_cache=False)
        except Captured:
            return tuple(values)
    raise ValueError("the candidate model did not use the requested layer")


def graph(call):
    call()
    obj = torch.cuda.CUDAGraph()
    with torch.cuda.graph(obj):
        buffers = call()
    return obj, buffers


def compare(q, k, v, g, beta):
    batch, length, heads, dim = v.shape
    cu = torch.arange(batch + 1, dtype=torch.int32, device=q.device) * length
    qf, kf, vf, gf, bf = (x.flatten(0, 1) for x in (q, k, v, g, beta))
    dest = torch.empty_like(vf)
    state = g.new_empty(batch, heads, dim, dim)

    def native():
        return deployed(qf, kf, vf, g=gf, beta=bf, cu_seqlens=cu, max_seqlen=length,
                        output=dest, output_state=state, output_final_state=True,
                        use_qk_l2norm_in_kernel=False, gate_domain="log", backend="flashinfer", use_cp=False)

    baseline, _ = graph(native)
    baseline.replay()
    ref_y, ref_h = dest.clone(), state.clone()
    base_ms = [milliseconds(baseline.replay)]
    times = []
    for tile in (64, 128):
        plan = build_plan([length] * batch, heads, q.device, cu.dtype, auto_cp=False)
        def candidate():
            # Calling the low-level SM120 kernel makes dispatch unambiguous on a 36-SM SKU.
            # The public route silently falls back to the deployed operator here.
            y, h = chunk_gated_delta_rule(q, k, v, g, beta, output_final_state=True,
                                          state_v_first=True, plan=plan, consumer_v_tile=tile)
            dest.copy_(y.flatten(0, 1))
            state.copy_(h)
            return dest, state

        cap, buffers = graph(candidate)
        cap.replay()
        first = [tensor.clone() for tensor in buffers]
        cap.replay()
        times.append(dict(tile=tile, ms=milliseconds(cap.replay), output=errors(dest, ref_y),
                          state=errors(state, ref_h),
                          repeat_exact=all(torch.equal(a, b) for a, b in zip(first, buffers, strict=True))))
    base_ms.append(milliseconds(baseline.replay))
    return dict(batch=batch, length=length, heads=heads, head_dim=dim, native_ms=base_ms, variants=times)


@torch.inference_mode()
def study(run, package):
    worker = load_worker(package, "sm120_recurrence")
    layers = [(n, m) for n, m in worker.model.named_modules() if hasattr(m, "normalized_qkv_prefill")]
    results = {}
    for bucket in ("short", "long"):
        panel = run / "panels" / f"search-{bucket}.jsonl"
        records = list(map(json.loads, panel.read_text().splitlines()[:4]))
        for b in (1, 4):
            for name, layer in (layers[0], layers[len(layers) // 2]):
                result = compare(*operands(worker, layer, records[:b]))
                result.update(panel_sha256=digest(panel), ids=[r["id"] for r in records[:b]])
                results[f"{bucket}/b{b}/{name}"] = result
                print(bucket, b, name, result["native_ms"], result["variants"], flush=True)
    return dict(cases=results, package=package_hashes(package), device=torch.cuda.get_device_name(),
                sms=torch.cuda.get_device_properties(0).multi_processor_count, flashinfer=flashinfer.__version__)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "package", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(study(a.run, a.package), indent=2, allow_nan=False) + "\n")
