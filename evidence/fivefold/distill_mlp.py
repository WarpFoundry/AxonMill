"""Train narrower prefill-only MLPs against paired BF16 targets and validate complete-model KL."""

import argparse
import importlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import triton

from axonmill.package import package_hashes
from axonmill.source import digest
from .calibration_panel import read_training_bank
from .exact_bank import load_worker
from .prefill_products import milliseconds
from .routed_ffn import moments, pack


def fp8_ste(value, scale):
    encoded = (value.detach()/scale).clamp(-448,448).to(torch.float8_e4m3fn).float() * scale
    return value + (encoded-value).detach()


def train(layer, observed, target, width, steps):
    # Every fourth complete calibration episode is held out for ranking the replacement.
    def subset(items, field, fit):
        return torch.cat([v[field] for i,v in enumerate(items) if (i%4 != 3) == fit]).cuda()
    x, y = subset(observed,0,True), subset(target,1,True)
    hold, wanted = subset(observed,0,False), subset(target,1,False)
    with torch.no_grad():
        gate, up = layer.gate_up(x.unsqueeze(0)).view(len(x),-1).chunk(2,-1)
        hidden = (F.silu(gate)*up).float()
        stock = layer.down_proj
        costs = hidden.square().mean(0)*stock.w.float().square().mean(0)
        keep = costs.topk(width).indices.sort().values
        pair = layer.gate_up.w.float()*layer.gate_up.s
        pair = pair[torch.cat([keep, keep+stock.in_features])].contiguous()
        features = fp8_ste(hidden[:,keep], .25)
        cov = features.T @ features
        cov.diagonal().add_(.03 * cov.diagonal().mean())
        dw = torch.cholesky_solve(features.T @ y.float(),torch.linalg.cholesky(cov)).T.contiguous()
    pair.requires_grad_()
    dw.requires_grad_()
    opt = torch.optim.AdamW([pair,dw],lr=.00022,weight_decay=0.)
    def simulate(data):
        a = fp8_ste(data.float(),.25).bfloat16()
        w = fp8_ste(pair,pair.detach().abs().amax().clamp_min(1.e-8)/448).bfloat16()
        d = fp8_ste(dw,dw.detach().abs().amax().clamp_min(1.e-8)/448).bfloat16()
        g,u = F.linear(a,w).chunk(2,-1)
        h = fp8_ste((F.silu(g)*u).float(),.25).bfloat16()
        return F.linear(h,d).float()
    @torch.no_grad()
    def error():
        total = sum((simulate(xx)-yy.float()).square().sum() for xx,yy in zip(hold.split(512),wanted.split(512)))
        return (total/wanted.float().square().sum()).item()
    before = error()
    rng = torch.Generator(device=x.device).manual_seed(19)
    for _ in range(steps):
        ix = torch.randint(len(x), (192,), device=x.device,generator=rng)
        true = y[ix].float()
        prediction = simulate(x[ix])
        loss = (prediction-true).square().mean()/true.square().mean().clamp_min(1.e-9)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        return pack(pair.detach(),type(stock)), pack(dw.detach(),type(stock)), dict(initial=before,trained=error())


def execute(x,gate,down,encode):
    rows = x.numel()//x.size(-1)
    product = gate(x)
    width = down.in_features
    physical = triton.cdiv(rows,16)*16
    codes = torch.empty((physical,width),device=x.device,dtype=down.w.dtype)
    encode[(physical,triton.cdiv(width,256))](product,codes.view(torch.uint8),rows,width,256)
    return down.project_encoded(codes,rows,x.shape[:-1],x.dtype)


def study(run, recipe, panel, risk, width, steps):
    torch.manual_seed(19)
    paths = [run/"packages"/n for n in ("base",recipe)]
    teacher, model = [load_worker(p,"student_mlp").model for p in paths]
    prior = json.loads(risk.read_text())["validation_loss"]["0.5"]
    terminal = len(model.model.language_model.layers)-1
    names = [n for n in sorted(prior,key=prior.get) if n.split(".")[-2] != str(terminal)][:6]
    layers = {n:model.get_submodule(n) for n in names}
    teachers = {n:teacher.get_submodule(n) for n in names}
    rows, checks, file_hashes = [], {}, {}
    for bank in ("flat","agent"):
        training, file_hashes[bank] = read_training_bank(panel, run, bank)
        # Interleave sources as selected in the disjoint manifest.
        rows.extend(training[:48])
        f = run/"fidelity-panels"/f"search-{bank}.jsonl"
        checks[bank] = list(map(json.loads,f.read_text().splitlines()))[12:24]
        file_hashes["check_"+bank] = digest(f)
    with torch.no_grad():
        observed, desired = moments(layers,model,rows), moments(teachers,teacher,rows)
    fp = importlib.import_module(next(iter(layers.values())).gate_up.__module__)
    native = importlib.import_module(fp.__package__+".mxfp8")
    losses, alternatives = {}, {}
    ops = torch.nn.ModuleList()
    for name, layer in layers.items():
        g,d,losses[name] = train(layer,observed[name],desired[name],width,steps)
        ops.extend((g,d))
        alternatives[name] = (g,d)
    native.bind(ops,paths[1],dict(minimum_rows=512,direct_minimum_rows=192,maximum_rows=8192))
    ranking = sorted(names,key=lambda n:losses[n]["trained"])
    originals = {n:m.forward for n,m in layers.items()}
    output, timing = {}, {}
    with torch.no_grad():
        n=ranking[0]
        xs = torch.cat([a for a,_ in observed[n]]).cuda()
        for m in (320,1024,1216,4096):
            x=xs[:m].unsqueeze(0)
            timing[m]={}
            for key, op in (("original",originals[n]),("trained",lambda v:execute(v,*alternatives[n],fp._swiglu_encode))):
                op(x)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    y=op(x)
                timing[m][key]=milliseconds(graph.replay)
        for count in (0,1,3,6):
            for n,op in layers.items():
                def run_layer(x,n=n):
                    return execute(x,*alternatives[n],fp._swiglu_encode) if x.size(1)>=64 else originals[n](x)
                op.forward = run_layer if n in ranking[:count] else originals[n]
            banks={}
            for bank, examples in checks.items():
                scores=[]
                for row in examples:
                    ids=torch.tensor([row["input_ids"][:2048]],device="cuda")
                    h1,h2=(net.base_model(input_ids=ids,use_cache=False).last_hidden_state[0] for net in (teacher,model))
                    kl=0.
                    for one,two in zip(h1.split(64),h2.split(64),strict=True):
                        p=teacher.get_output_embeddings()(one).float().log_softmax(-1)
                        q=model.get_output_embeddings()(two).float().log_softmax(-1)
                        kl += (p.exp()*(p-q)).sum(dtype=torch.float64).item()
                    scores.append(dict(id=row["id"],kl=kl/ids.size(1)))
                banks[bank]=dict(mean=sum(r["kl"] for r in scores)/len(scores),scores=scores)
            output[count]=banks
            print(count,{b:v["mean"] for b,v in banks.items()},flush=True)
    return dict(width=width, steps=steps, seed=19, ranking=ranking, local_errors=losses,
                times_ms=timing, timed_layer=ranking[0], quality=output, calibration_ids=[r["id"] for r in rows],
                panels=file_hashes, packages=[package_hashes(p) for p in paths], device=torch.cuda.get_device_name())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("recipe")
    p.add_argument("panel",type=Path)
    p.add_argument("risk",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--width",type=int,default=1024)
    p.add_argument("--steps",type=int,default=180)
    a=p.parse_args()
    a.output.write_text(json.dumps(study(a.run,a.recipe,a.panel,a.risk,a.width,a.steps),indent=2,allow_nan=False)+"\n")
