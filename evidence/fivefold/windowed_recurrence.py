"""Compare prefill recurrence partitions on deployed Q/K/V, including cache and packing costs."""

import argparse
from itertools import accumulate
import json
from pathlib import Path

import torch
from flashinfer.gdn_prefill import chunk_gated_delta_rule

from axonmill.package import package_hashes
from axonmill.source import digest
from .exact_bank import load_worker
from .prefill_products import milliseconds


def layout(batch, length, chunk, overlap, device):
    spans, take, output_rows, final = [], [], [], []
    for lane in range(batch):
        for offset in range(0,length,chunk):
            start = max(0, offset - overlap)
            stop = min(length, offset + chunk)
            output_rows.extend(range(len(take) + offset-start,len(take) + stop-start))
            take.extend(range(lane*length+start,lane*length+stop))
            spans.append(stop-start)
        final.append(len(spans)-1)
    cu = torch.tensor([0,*accumulate(spans)],dtype=torch.int32,device=device)
    indices = [torch.tensor(v,device=device) for v in (take,output_rows,final)]
    return cu,*indices,max(spans)


def launch_plan(x, batch, length, chunk, overlap):
    q,k,v,g,beta = x
    cu,take,restore,final,maxlen = layout(batch,length,chunk,overlap,q.device)
    heads,dim = v.shape[-2:]
    y = v.new_empty((len(take),heads,dim))
    cache = g.new_empty((len(cu)-1,heads,dim,dim))
    def execute():
        z = (q,k,v,g,beta)
        if overlap and len(take)>len(q):
            z = tuple(t.index_select(0,take) for t in z)
        chunk_gated_delta_rule(*z[:3],g=z[3],beta=z[4],cu_seqlens=cu,
                               output=y,output_state=cache,output_final_state=True,
                               use_qk_l2norm_in_kernel=False, gate_domain="log",backend="flashinfer",
                               max_seqlen=maxlen,use_cp=False)
        out = y.index_select(0,restore) if len(take)>len(q) else y
        state = cache.index_select(0,final) if len(final)<len(cache) else cache
        return out,state
    return execute


def capture(worker, ids, mask, indices):
    layers = worker.model.model.language_model.layers
    operands = {}
    def wrap(i, forward):
        def record(q,k,v,*,g,beta,**kwargs):
            if kwargs.get("use_qk_l2norm_in_kernel") or kwargs.get("initial_state") is not None:
                raise ValueError("expected normalized independent prefill operands")
            operands[i] = tuple(t.flatten(0,1).contiguous() for t in (q,k,v,g.float(),beta.float()))
            return forward(q,k,v,g=g,beta=beta,**kwargs)
        return record
    methods = {i:layers[i].linear_attn.chunk_gated_delta_rule for i in indices}
    try:
        for i,fn in methods.items():
            layers[i].linear_attn.chunk_gated_delta_rule=wrap(i,fn)
        worker.model.base_model(input_ids=ids,attention_mask=mask,use_cache=False)
    finally:
        for i,fn in methods.items():
            layers[i].linear_attn.chunk_gated_delta_rule=fn
    if set(operands)!=set(indices):
        raise ValueError("missing recurrence calls")
    return operands


def timed(fn):
    fn()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs=fn()
    graph.replay()
    return tuple(t.clone() for t in outputs),milliseconds(graph.replay)


def compare(actual, ref):
    d=(actual.float()-ref.float()).flatten(1)
    r=ref.float().flatten(1)
    return dict(relative_l2=(d.norm()/r.norm()).item(),
                max_row_relative=(d.norm(dim=1)/r.norm(dim=1).clamp_min(1.e-8)).max().item())


@torch.inference_mode()
def measure(package, panels):
    worker=load_worker(package,"window")
    recurrent=[i for i,l in enumerate(worker.model.model.language_model.layers) if hasattr(l,"linear_attn")]
    selected=[recurrent[0],recurrent[len(recurrent)//2],recurrent[-1]]
    cases={}
    for name in ("short","long"):
        path=panels/f"search-{name}.jsonl"
        prompts=list(map(json.loads,path.read_text().splitlines()))[:4]
        for b in (1,4):
            state=worker.open("rsi-generate",dict(input_ids=[p["input_ids"] for p in prompts[:b]],output_tokens=1))
            t=state.ids.size(1)
            ops=capture(worker,state.ids,state.mask,selected)
            for i,x in ops.items():
                reference,base_ms=timed(launch_plan(x,b,t,t,0))
                results=[]
                for chunk in (128,256,512):
                    if chunk>=t:
                        continue
                    for halo in (0,32,64):
                        (y,s),ms=timed(launch_plan(x,b,t,chunk,halo))
                        results.append(dict(chunk=chunk,overlap=halo,ms=ms,speedup=base_ms/ms,
                                            output=compare(y,reference[0]),cache=compare(s,reference[1])))
                cases[f"{name}/b{b}/layer{i}"]=dict(base_ms=base_ms,trials=results,length=t,ids=[r["id"] for r in prompts[:b]],
                                                     panel_sha256=digest(path))
                best=max(results,key=lambda x:x["speedup"])
                print(name,b,i,best,flush=True)
    return dict(package=package_hashes(package),device=torch.cuda.get_device_name(),cases=cases)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("package","panels","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(measure(a.package,a.panels),indent=2,allow_nan=False)+"\n")
