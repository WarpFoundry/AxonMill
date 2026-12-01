"""Isolate batch-four prefix padding, cache ownership, logits and latency on a sealed model."""

import argparse
import gc
import importlib
import json
from pathlib import Path
from time import monotonic

import torch

from axonmill.package import package_hashes
from axonmill.source import digest
from .batch_prefix_parity import divergences
from .exact_bank import load_worker


@torch.inference_mode()
def study(package, panel, capacities):
    worker = load_worker(package, "bucket")
    model = worker.model
    body = model.model.language_model
    ids = torch.arange(max(capacities), device=body.embed_tokens.weight.device)[None, :]
    tables = body.rotary_emb(body.embed_tokens.weight,ids)
    graph_type = importlib.import_module(worker.__module__.rsplit(".",1)[0]+".text_prefill").PrefixGraph
    rows = [r for r in map(json.loads,panel.read_text().splitlines()) if len(r["input_ids"]) >= max(capacities) + 8]
    if len(rows) < 16:
        raise ValueError("the panel needs sixteen sufficiently long records")
    opts = dict(use_cache=True,logits_to_keep=1)
    eager = model.forward.__wrapped__
    cases = []
    for cap in capacities:
        start = monotonic()
        graph = graph_type(model,tables,cap,True,4,False)
        torch.cuda.synchronize()
        setup = monotonic()-start
        for bank, lengths in enumerate(([cap,cap-1,cap-17,cap-7],
                                        [cap-1,cap-20,cap-4,cap-9],
                                        [cap-3,cap-12,cap-9,cap-7],
                                        [cap-18,cap-23,cap-27,cap-19])):
            records=rows[bank*4:bank*4+4]
            state = worker.open("rsi-generate",dict(input_ids=[r["input_ids"][:n] for r,n in zip(records,lengths,strict=True)],output_tokens=9))
            mask = state.mask
            def ordinary():
                r=eager(input_ids=state.ids,attention_mask=mask,**opts)
                return r.logits,r.past_key_values
            timing={}
            results={}
            for tag,fn in (("eager",ordinary),("graph",lambda:graph.replay(state.ids,mask))):
                for _ in range(2):
                    fn()
                torch.cuda.synchronize()
                t=monotonic()
                for _ in range(8):
                    results[tag]=fn()
                torch.cuda.synchronize()
                timing[tag]=(monotonic()-t)*125
            ref, base_cache=results["eager"]
            opt, test_cache=results["graph"]
            first=divergences(ref,opt)
            drift=[]
            for base_layer,other in zip(base_cache.layers,test_cache.layers,strict=True):
                key="recurrent_states" if hasattr(base_layer,"recurrent_states") else "keys"
                u,v=(getattr(l,key).float() for l in (base_layer,other))
                drift.append((u-v).norm().div(u.norm().clamp_min(1e-12)).item())
            graph.replay(torch.roll(state.ids,1,0),torch.roll(mask,1,0))
            cached=[]
            for step in range(8):
                token=torch.tensor([[r["input_ids"][n+step]] for r,n in zip(records,lengths,strict=True)],device="cuda")
                mask=torch.cat((mask,torch.ones_like(mask[:,:1])),1)
                pa=eager(input_ids=token,attention_mask=mask,past_key_values=base_cache,**opts)
                pb=eager(input_ids=token,attention_mask=mask,past_key_values=test_cache,**opts)
                cached.append(divergences(pa.logits,pb.logits))
                base_cache,test_cache=pa.past_key_values,pb.past_key_values
            cases.append(dict(cap=cap,lengths=lengths,ids=[r["id"] for r in records],setup_s=setup,
                              prefill_ms=timing,prefill_kl=first,cached_kl=cached,per_layer_cache_rms=drift))
            print(cap,max(lengths),timing,max(first),max(map(max,cached)),flush=True)
        del graph
        gc.collect()
        torch.cuda.empty_cache()
    return dict(package=package_hashes(package),panel_sha256=digest(panel),cases=cases,device=torch.cuda.get_device_name())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("package",type=Path)
    p.add_argument("panel",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--capacities",nargs="+",type=int,default=[304,320,1024])
    a=p.parse_args()
    a.output.write_text(json.dumps(study(a.package,a.panel,a.capacities),indent=2,allow_nan=False)+"\n")
