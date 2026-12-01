"""Run a dense SwiGLU as one fixed expert with fused SM120 prefill kernels."""

import argparse
from contextlib import ExitStack
from importlib import import_module
from unittest.mock import patch
import gc
import json
from pathlib import Path

import torch

from flashinfer.fused_moe import api
from flashinfer.fused_moe.layer import MoELayer

from axonmill.package import package_hashes
from axonmill.source import digest
from .exact_bank import load_worker
from .prefill_products import milliseconds


def fp8_interop(stack):
    # Older torch DLPack exporters reject FP8 even though the storage is byte-addressable.
    # Preserve the tensor geometry and restore the exact CuTe element type on the view.
    import cutlass
    from cutlass.cute.runtime import from_dlpack
    try:
        torch.empty(1, dtype=torch.float8_e4m3fn).__dlpack__()
        return False
    except RuntimeError as exc:
        if "dlpack" not in str(exc).lower():
            raise
    def convert(value, *args, **kwargs):
        if value.dtype != torch.float8_e4m3fn:
            return from_dlpack(value, *args, **kwargs)
        result = from_dlpack(value.view(torch.uint8), *args, **kwargs)
        result.element_type = cutlass.Float8E4M3FN
        return result
    prefix = "flashinfer.fused_moe.cute_dsl.blackwell_sm12x."
    for name in ("kernel_moe_fp8_fc1_act_q1", "kernel_moe_fp8_fc2_finalize"):
        stack.enter_context(patch.object(import_module(prefix + name), "from_dlpack", convert))
    return True


def block128(matrix):
    n, k = matrix.shape
    tiles = matrix.float().reshape(n//128, 128, k//128, 128)
    scale = tiles.abs().amax((1,3)).clamp_min(1.e-12) / 448
    w = (tiles / scale[:,None,:,None]).to(torch.float8_e4m3fn).reshape(n,k)
    return w.contiguous().unsqueeze(0), scale.T.contiguous().unsqueeze(0)


def prepare(mlp, backend):
    up, gate, down = (p.weight for p in (mlp.up_proj, mlp.gate_proj, mlp.down_proj))
    i, h = up.shape
    # The public preparation APIs use [up, gate]. The SM12x FP8 kernel's
    # native gate tiles start at offset I as well.
    w1 = torch.cat([up,gate],0)
    if backend == "sm12x_fp8":
        selected = api.SM12xFp8Config()
        quant = api.QuantFormat.DeepSeekFp8
        view = selected.prepare_weights(*block128(w1), *block128(down))
        act = quant
    else:
        options = {"b12x_nvfp4":(api.B12xNvfp4Config,api.QuantFormat.NVFP4),
                   "b12x_w4a16":(api.B12xW4A16Config,api.QuantFormat.BF16)}
        kind, act = options[backend]
        selected = kind()
        quant = api.QuantFormat.NVFP4
        if backend == "b12x_w4a16":
            from flashinfer.fused_moe.prepare import _quantize_nvfp4_per_expert
            view = selected.prepare_weights(*_quantize_nvfp4_per_expert(w1[None]),
                                            *_quantize_nvfp4_per_expert(down[None]))
        else:
            view = selected.prepare_weights(w1[None], down[None], num_local_experts=1,
                                            hidden_size=h, intermediate_size=i, device=up.device)
    config = api.MoEConfig(routing=api.RoutingConfig(num_experts=1, top_k=1),
                           experts=api.ExpertConfig(intermediate_size=i),
                           quant=api.QuantConfig(weight=quant, activation=act),
                           backend=api.BackendOptions(candidates=(selected,)),
                           execution=api.ExecutionConfig(tune_max_num_tokens=4096))
    weights = api.MoEWeightPack()
    weights.prepare_for(backend,view)
    layer = MoELayer(config,device=up.device)
    return layer, weights


@torch.inference_mode()
def measure(run, candidate, backend):
    paths = [run / "packages" / name for name in ("base", candidate)]
    base = load_worker(paths[0], "base").model.model.language_model
    decoder = base.layers[0]
    native = decoder.mlp
    layer, weights = prepare(native, backend)
    cases, inputs = {}, {}
    class Captured(Exception):
        pass
    def capture(module, xs):
        inputs["x"] = xs[0].contiguous()
        raise Captured()
    handle = native.register_forward_pre_hook(capture)
    try:
        for panel in ("short","long"):
            path = run / "panels" / f"search-{panel}.jsonl"
            rows = list(map(json.loads,path.read_text().splitlines()))
            for b in (1,4):
                selected = rows[:b]
                length = max(len(r["input_ids"]) for r in selected)
                ids = torch.tensor([[0]*(length-len(r["input_ids"])) + r["input_ids"] for r in selected],device="cuda")
                try:
                    base(input_ids=ids, use_cache=False)
                except Captured:
                    inputs[panel,b] = inputs.pop("x")
                cases[f"{panel}/b{b}"] = dict(panel_sha256=digest(path), ids=[r["id"] for r in selected])
    finally:
        handle.remove()
    del base, decoder
    gc.collect()
    candidate_mlp = load_worker(paths[1],"candidate").model.model.language_model.layers[0].mlp
    for (panel,b),x in inputs.items():
        m = x.numel() // x.size(-1)
        ids = torch.zeros((m,1),device=x.device,dtype=torch.int32)
        scores = torch.ones((m,1),device=x.device,dtype=torch.float32)
        packed = api.MoEActivationPack(x.view(m,-1),None,ids,scores)
        ops = dict(bf16=lambda:native(x), deployed=lambda:candidate_mlp(x),
                   fused=lambda:layer(packed,weights).view_as(x))
        ref = ops["bf16"]().float()
        measures = {}
        for name, op in ops.items():
            val = op().float()
            if not val.isfinite().all():
                raise ValueError(f"non-finite output from {name}")
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                held = op()
            graph.replay()
            replay = held.float().clone()
            eager_again = op().float()
            graph.replay()
            denom = val.norm().clamp_min(1.e-9)
            drift = dict(eager_repeat=((eager_again-val).norm()/denom).item(),
                         eager_to_graph=((replay-val).norm()/denom).item(),
                         graph_repeat=((held.float()-replay).norm()/denom).item())
            if not all(torch.isfinite(t).all() for t in (eager_again,replay,held)):
                raise ValueError(f"non-finite replay from {name}")
            measures[name] = dict(ms=milliseconds(graph.replay), relative_l2=((val-ref).norm()/ref.norm()).item(),
                                  graph_matches_eager=torch.equal(val,replay), replay_relative_l2=drift)
        case = cases[f"{panel}/b{b}"]
        case.update(tokens=m, hidden=x.size(-1), times=measures,
                    deployed_over_fused=measures["deployed"]["ms"]/measures["fused"]["ms"])
        print(panel,b,case["deployed_over_fused"],measures["fused"],flush=True)
    return dict(backend=backend, protocol="One fixed expert, routing score one, full dense MLP graph including input packing",
                cases=cases, device=torch.cuda.get_device_name(), packages=[package_hashes(p) for p in paths])


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("candidate")
    p.add_argument("backend",choices=("sm12x_fp8","b12x_nvfp4","b12x_w4a16"))
    p.add_argument("output",type=Path)
    a=p.parse_args()
    with ExitStack() as stack:
        adapted = a.backend == "sm12x_fp8" and fp8_interop(stack)
        report = measure(a.run,a.candidate,a.backend)
        report["fp8_dlpack_byte_view"] = adapted
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
