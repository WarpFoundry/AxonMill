"""Compare captured serial and context-parallel DeltaNet prefill on real first-layer activations."""

import argparse
from itertools import accumulate
import json
from pathlib import Path
from unittest.mock import patch

import flashinfer
from flashinfer.gdn_prefill import chunk_gated_delta_rule
import torch

from axonmill.source import digest
from .exact_bank import load_worker
from .prefill_products import milliseconds


def capture_operands(model, layer, rows):
    parts = []

    class HaveOperands(Exception):
        pass

    def intercept(q, k, v, *, g, beta, **kwargs):
        if not kwargs["use_qk_l2norm_in_kernel"] or kwargs["initial_state"] is not None:
            raise ValueError("unexpected recurrence contract")
        parts.append(tuple(x.squeeze(0).contiguous() for x in (q, k, v, g.float(), beta.float())))
        raise HaveOperands

    with patch.object(layer, "chunk_gated_delta_rule", intercept):
        for row in rows:
            ids = torch.tensor([row["input_ids"]], device=model.device)
            try:
                model.base_model(input_ids=ids, use_cache=False)
            except HaveOperands:
                continue
            raise ValueError("the model did not invoke the expected prefill operation")
    return [torch.cat(tensors) for tensors in zip(*parts, strict=True)]


def errors(value, reference):
    delta = (value.float() - reference.float())
    return dict(relative_l2=(delta.norm() / reference.float().norm()).item(),
                max_absolute=delta.abs().max().item())


@torch.inference_mode()
def measure(run, output):
    model = load_worker(run / "packages/base", "gdn_parallel").model
    layer = next(m for m in model.modules() if hasattr(m, "chunk_gated_delta_rule"))
    report = dict(device=torch.cuda.get_device_name(), flashinfer=flashinfer.__version__,
                  source=json.loads((run / "packages/base/source.json").read_text()), cases={})
    for panel in ("short", "long"):
        fixture = run / "panels" / f"search-{panel}.jsonl"
        rows = list(map(json.loads, fixture.read_text().splitlines()))[:4]
        for batch in (1, 4):
            selected = rows[:batch]
            q, k, v, gate, beta = capture_operands(model, layer, selected)
            lengths = [len(r["input_ids"]) for r in selected]
            cu = torch.tensor([0, *accumulate(lengths)], device=v.device, dtype=torch.int32)
            ref = None
            results = {}
            for route, cp in (("serial", False), ("parallel", True)):
                dest = torch.empty_like(v)
                state = torch.empty(batch, v.size(1), v.size(2), k.size(2), device=v.device)
                def execute():
                    chunk_gated_delta_rule(q, k, v, g=gate, beta=beta, cu_seqlens=cu,
                                           output_final_state=True, output=dest, output_state=state,
                                           use_qk_l2norm_in_kernel=True, gate_domain="log",
                                           max_seqlen=max(lengths), use_cp=cp, backend="flashinfer")
                execute()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    execute()
                graph.replay()
                if ref is None:
                    ref = (dest.clone(), state.clone())
                results[route] = dict(graph_ms=milliseconds(graph.replay),
                                      output=errors(dest, ref[0]), final_state=errors(state, ref[1]))
            case = dict(ids=[r["id"] for r in selected], lengths=lengths, panel_sha256=digest(fixture),
                        routes=results)
            print(panel, batch, results, flush=True)
            report["cases"][f"{panel}/b{batch}"] = case
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    measure(args.run, args.output)
