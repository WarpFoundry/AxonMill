"""Distill small prefill FFNs and route the least costly tokens through them on the real model."""

import argparse
from collections import defaultdict, deque
import json
from pathlib import Path
from time import monotonic

import torch
import triton
import triton.language as tl

from axonmill.package import package_hashes
from axonmill.source import digest
from .exact_bank import load_worker
from .prefill_products import milliseconds


def stratified(path):
    strata = defaultdict(deque)
    seen=set()
    for row in map(json.loads,path.read_text().splitlines()):
        episode = row.get("episode_id") or row["id"]
        if episode not in seen:
            strata[row["source"],row["domain"]].append(row)
            seen.add(episode)
    # Reserve independently drawn real episodes in each repeated stratum.
    fit,check=[],[]
    for group in strata.values():
        if len(group)>=2:
            fit.append(group.popleft())
            check.append(group.popleft())
    pools=list(strata.values())
    while any(pools):
        for g in pools:
            if g:
                (fit if len(fit)<=len(check) else check).append(g.popleft())
    return fit,check[:max(12,len(strata))]


@triton.jit
def _score(X, C, Out, Width:tl.constexpr, B:tl.constexpr):
    row=tl.program_id(0)
    col=tl.arange(0,B)
    x=tl.load(X+row*Width+col,col<Width,0).to(tl.float32)
    linear=tl.load(C+col,col<Width,0)
    square=tl.load(C+Width+col,col<Width,0)
    tl.store(Out+row,tl.sum(x*linear+x*x*square,0))


def moments(layers, model, rows):
    data={name:[] for name in layers}
    def record(name):
        def hook(module,args,output):
            x=args[0].flatten(0,-2)
            y=output.reshape(len(x),-1)
            pick=torch.linspace(0,len(x)-1,min(len(x),192),device=x.device).long()
            data[name].append((x[pick].cpu(),y[pick].cpu()))
        return hook
    handles=[op.register_forward_hook(record(name)) for name,op in layers.items()]
    try:
        for row in rows:
            model.base_model(input_ids=torch.tensor([row["input_ids"][:1536]],device="cuda"),use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return data


def pack(w,cls):
    s=w.abs().amax().clamp_min(1.e-10).reshape(1)/448.
    return cls((w/s).clamp(-448,448).to(torch.float8_e4m3fn).contiguous(),s,"gemv")


def fit(mlp, observations,width):
    xs,ys=([s[j].cuda() for s in observations] for j in (0,1))
    x,y=torch.cat(xs),torch.cat(ys)
    nx=[len(a) for a in xs]
    # Give every calibration episode equal weight. Hold whole episodes out for estimating routing loss.
    train=torch.cat([torch.full((n,),i%4!=3,device="cuda") for i,n in enumerate(nx)])
    scale=torch.cat([torch.full((n,),(1/n)**.5,device="cuda") for n in nx])
    pair=mlp.gate_up(x.unsqueeze(0)).view(len(x),-1)
    g,u=pair.chunk(2,-1)
    z=(torch.nn.functional.silu(g)*u).float()
    importance=(z[train]*scale[train,None]).square().sum(0)*mlp.down_proj.w.float().square().sum(0)
    keep=importance.topk(width).indices.sort().values
    stock=mlp.gate_up
    codes=stock.w.view(torch.uint8)[torch.cat([keep,keep+z.size(1)])].contiguous().view(stock.w.dtype)
    gate=type(stock)(codes,stock.s,"gemv")
    # Fit the down matrix to the actual encoded activations of the compact gate.
    a,b=gate(x.unsqueeze(0)).view(len(x),2*width).chunk(2,-1)
    features=((torch.nn.functional.silu(a)*b).float()*4).clamp(-448,448).to(stock.w.dtype).float()*.25
    h=features[train]*scale[train,None]
    cov=h.T@h
    cov.diagonal().add_(.02*cov.diagonal().mean())
    down_weight=torch.cholesky_solve(h.T@(y[train].float()*scale[train,None]),torch.linalg.cholesky(cov)).T.contiguous()
    down=pack(down_weight,type(stock))
    approx=features@(down.w.float()*down.s).T
    error=(approx-y.float()).square().mean(1).clamp_min(1.e-12).log()
    fx=x.float()
    design=torch.cat((fx,fx.square()),1)
    # Predict absolute error using only the MLP input available before routing.
    center=design[train].mean(0)
    stdev=design[train].std(0).clamp_min(.01)
    d=(design[train]-center)/stdev*scale[train,None]
    cov=d.T@d
    cov.diagonal().add_(.5*cov.diagonal().mean())
    target=(error[train]-error[train].mean())*scale[train]
    router=torch.cholesky_solve((d.T@target)[:,None],torch.linalg.cholesky(cov)).flatten()/stdev
    evaluation=(~train).nonzero().flatten()
    order=evaluation[(design[evaluation]@router).argsort()]
    risk={}
    for frac in (.25,.5):
        low=order[:int(len(order)*frac)]
        risk[frac]=((approx[low]-y[low].float()).square().sum()/y[low].float().square().sum().clamp_min(1.e-10)).item()
    return gate,down,router.contiguous(),risk


def routed(ordinary,gate,down,router,encode,fraction):
    def forward(x):
        b,t,k=x.shape
        rows=b*t
        use=int(rows*fraction)//16*16
        if use<16 or t<=1:
            return ordinary(x)
        x2=x.reshape(rows,k)
        score=x.new_empty((rows,),dtype=torch.float32)
        _score[(rows,)](x2.contiguous(),router,score,k,triton.next_power_of_2(k))
        order=score.argsort()
        cheap,full=order[:use],order[use:]
        regular=ordinary(x2.index_select(0,full).unsqueeze(0)).view(len(full),k)
        pair=gate(x2.index_select(0,cheap).unsqueeze(0))
        mid=down.in_features
        a=x.new_empty((use,mid),dtype=down.w.dtype)
        encode[(use,triton.cdiv(mid,256))](pair,a.view(torch.uint8),use,mid,256)
        small=down.project_encoded(a,use,(use,),x.dtype)
        out=torch.empty_like(x2)
        out.index_copy_(0,full,regular)
        out.index_copy_(0,cheap,small)
        return out.view_as(x)
    return forward


@torch.inference_mode()
def measure(run,recipe,width):
    import importlib
    start=monotonic()
    paths={"base":run/"packages/base", "candidate":run/"packages"/recipe}
    teacher,model=(load_worker(p,k).model for k,p in paths.items())
    layers={n:m for n,m in model.named_modules() if n.endswith(".mlp") and hasattr(m,"finish_pair")}
    ordinary={n:m.forward for n,m in layers.items()}
    checks,fit_ids,hashes={}, {}, {}
    fit_rows=[]
    for bank in ("flat","agent"):
        p=run/"fidelity-panels"/f"search-{bank}.jsonl"
        fit_rows_bank,checks[bank]=stratified(p)
        fit_rows.extend(fit_rows_bank)
        fit_ids[bank]=[r["id"] for r in fit_rows_bank]
        hashes[bank]=digest(p)
    data=moments(layers,model,fit_rows)
    ops=torch.nn.ModuleList()
    methods={.25:{},.5:{}}
    loss={.25:{},.5:{}}
    first=next(iter(layers.values())).gate_up
    fp=importlib.import_module(first.__module__)
    native=importlib.import_module(fp.__package__+".mxfp8")
    examples={}
    for name,layer in layers.items():
        rows=data.pop(name)
        if len(rows)!=len(fit_rows):
            raise ValueError("incomplete FFN calibration")
        if not examples:
            examples[name]=torch.cat([a for a,_ in rows]).cuda()
        gate,down,router,risks=fit(layer,rows,width)
        ops.extend((gate,down))
        for f in methods:
            loss[f][name]=risks[f]
            methods[f][name]=routed(ordinary[name],gate,down,router,fp._swiglu_encode,f)
    native.bind(ops,paths["candidate"],dict(minimum_rows=512,direct_minimum_rows=192,maximum_rows=8192))
    timings={}
    name,pool=next(iter(examples.items()))
    for rows in (320,1024,1216,4096):
        x=pool[torch.arange(rows,device="cuda")%len(pool)].view(1,rows,-1)
        sample={}
        for tag,fn in (("original",ordinary[name]),*((str(f),methods[f][name]) for f in methods)):
            fn(x)
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn(x)
            sample[tag]=milliseconds(g.replay)
        timings[rows]=sample
    results={}
    for frac,count in ((.25,0),(.25,6),(.25,12),(.25,len(layers)),(.5,6),(.5,12),(.5,len(layers))):
        selected=sorted(loss[frac],key=loss[frac].get)[:count]
        for n,op in layers.items():
            op.forward=methods[frac][n] if n in selected else ordinary[n]
        banks={}
        for bank,records in checks.items():
            scores=[]
            for rec in records:
                ids=torch.tensor([rec["input_ids"][:2048]],device="cuda")
                h1,h2=(m.base_model(input_ids=ids,use_cache=False).last_hidden_state[0] for m in (teacher,model))
                total=0.
                for pos in range(0,len(h1),96):
                    p,q=(m.get_output_embeddings()(h[pos:pos+96]).float().log_softmax(-1)
                         for m,h in ((teacher,h1),(model,h2)))
                    total+=(p.exp()*(p-q)).sum(dtype=torch.float64).item()
                scores.append(dict(id=rec["id"],positions=len(h1),kl=total/len(h1)))
            banks[bank]=dict(mean=sum(s["kl"] for s in scores)/len(scores),scores=scores)
        results[f"{frac}/{count}"]=dict(selected=selected,banks=banks)
        print(frac,count,{b:v["mean"] for b,v in banks.items()},flush=True)
    return dict(width=width,timed_layer=name,timing_ms=timings,validation_loss=loss,results=results,
                fit_ids=fit_ids,panel_sha256=hashes,packages={k:package_hashes(p) for k,p in paths.items()},
                device=torch.cuda.get_device_name(),seconds=monotonic()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("recipe")
    p.add_argument("output",type=Path)
    p.add_argument("--width",type=int,default=512)
    args=p.parse_args()
    args.output.write_text(json.dumps(measure(args.run,args.recipe,args.width),indent=2,allow_nan=False)+"\n")
