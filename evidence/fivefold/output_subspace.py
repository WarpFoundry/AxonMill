"""Test activation-fitted FP8 factorizations of down and recurrent output projections."""

import argparse
import importlib
import json
from pathlib import Path
from time import monotonic

import torch

from axonmill.package import package_hashes
from axonmill.source import digest
from .exact_bank import load_worker
from .prefill_products import milliseconds
from .prefill_rank import panel


def fit(op, observations, rank, fp8):
    # The output eigenspace minimizes projection loss for the observed row distribution.
    cov = sum(y.T @ y / len(y) for y in observations) / len(observations)
    energy, basis = torch.linalg.eigh(cov)
    basis = basis[:, -rank:].contiguous()
    # Scale each latent coordinate to approximately unit RMS before the fixed FP8 encoder.
    std = energy[-rank:].clamp_min(1.e-10).sqrt()
    first = (basis.T @ (op.w.float()*op.s)) / std[:,None]
    second = basis * std[None,:]
    def encode(weight):
        s = weight.abs().amax().reshape(1).clamp_min(1.e-12) / 448
        return fp8((weight/s).clamp(-448,448).to(op.w.dtype).contiguous(),s,"gemv")
    left,right = encode(first),encode(second)
    loss = energy[:-rank].clamp_min(0).sum()/energy.clamp_min(0).sum()
    def project(a, rows, prefix, dtype):
        latent = left.project_encoded(a,rows,prefix,dtype)
        return right(latent)
    return project,left,right,loss.item()


@torch.inference_mode()
def study(run, recipe, rank):
    start=monotonic()
    paths={side:run/"packages"/name for side,name in (("base","base"),("candidate",recipe))}
    teacher,model = (load_worker(p,side).model for side,p in paths.items())
    package = paths["candidate"]
    modules = {n:op for n,op in model.named_modules() if n.endswith((".mlp.down_proj",".linear_attn.out_proj"))
               and hasattr(op,"native_into") and rank<op.out_features}
    if not modules:
        raise ValueError("the package does not expose compatible FP8 output projections")
    first=next(iter(modules.values()))
    native=importlib.import_module(first.__module__.rsplit(".",1)[0]+".mxfp8")
    moments = {name:[] for name in modules}
    originals={name:op.project_encoded for name,op in modules.items()}
    fit_ids,checks,hashes={},{},{}
    def capture(name):
        def project(a,rows,prefix,dtype):
            out=originals[name](a,rows,prefix,dtype)
            pick=torch.linspace(0,rows-1,min(rows,192),device=a.device).long()
            moments[name].append(out.reshape(rows,-1)[pick].float())
            return out
        return project
    for name,op in modules.items():
        op.project_encoded=capture(name)
    for bank in ("flat","agent"):
        path=run/"fidelity-panels"/f"search-{bank}.jsonl"
        batches=panel(path,12,12)
        fit_ids[bank]=[r["id"] for r in batches["fit"]]
        hashes[bank]=digest(path)
        for r in batches["fit"]:
            ids=torch.tensor([r["input_ids"][:1536]],device="cuda")
            model.base_model(input_ids=ids,use_cache=False)
        checks[bank]=batches["check"]
    transforms,losses={},{}
    compressed=torch.nn.ModuleList()
    for name,op in modules.items():
        op.project_encoded=originals[name]
        if len(moments[name]) != sum(map(len,fit_ids.values())):
            raise ValueError(f"missing output activations at {name}")
        transforms[name],left,right,losses[name]=fit(op,moments.pop(name),rank,type(op))
        compressed.extend((left,right))
    native.bind(compressed, package,dict(minimum_rows=512,direct_minimum_rows=192,maximum_rows=8192))
    ordered=sorted(losses,key=losses.get)
    timing={}
    for suffix in (".mlp.down_proj",".linear_attn.out_proj"):
        name=next(n for n in ordered if n.endswith(suffix))
        op=modules[name]
        for rows in (320,1024,1216,4096):
            x=torch.randn(rows,op.in_features,device="cuda").to(op.w.dtype)
            sample={}
            for tag,fn in (("full",originals[name]),("factorized",transforms[name])):
                def call():
                    return fn(x,rows,(rows,),torch.bfloat16)
                call()
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    call()
                sample[tag]=milliseconds(g.replay)
            timing[f"{name}/{rows}"]=sample
    scores={}
    for count in (0,4,12,len(ordered)):
        for i,name in enumerate(ordered):
            modules[name].project_encoded=transforms[name] if i<count else originals[name]
        scores[count]={}
        for bank,records in checks.items():
            results=[]
            for r in records:
                ids=torch.tensor([r["input_ids"][:2048]],device="cuda")
                hs=[m.base_model(input_ids=ids,use_cache=False).last_hidden_state[0] for m in (teacher,model)]
                total=0.
                for pos in range(0,ids.size(1),96):
                    p,q=(m.get_output_embeddings()(h[pos:pos+96]).float().log_softmax(-1)
                         for m,h in zip((teacher,model),hs))
                    total+=(p.exp()*(p-q)).sum(dtype=torch.float64).item()
                results.append(dict(id=r["id"],positions=ids.size(1),kl=total/ids.size(1)))
            scores[count][bank]=dict(mean=sum(r["kl"] for r in results)/len(results),scores=results)
        print(count,{k:v["mean"] for k,v in scores[count].items()},flush=True)
    return dict(rank=rank,ordered=ordered,relative_discarded_energy=losses,timing_ms=timing,scores=scores,
                packages={s:package_hashes(p) for s,p in paths.items()},panel_sha256=hashes,fit_ids=fit_ids,
                device=torch.cuda.get_device_name(),seconds=monotonic()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("recipe")
    p.add_argument("output",type=Path)
    p.add_argument("--rank",type=int,default=512)
    args=p.parse_args()
    torch.manual_seed(743)
    args.output.write_text(json.dumps(study(args.run,args.recipe,args.rank),indent=2,allow_nan=False)+"\n")
