"""Check fresh/past cache ownership, per-lane logits, memory and exact-width graph throughput."""

import argparse
import gc
import json
from pathlib import Path
from statistics import median
from time import monotonic

import torch

from axonmill.package import package_hashes
from .recurrent_graph_impl import PrefillStack
from axonmill.source import digest
from .batch_prefix_parity import divergences
from .exact_bank import load_worker


@torch.inference_mode()
def measure(pkg, panel, widths):
    worker = load_worker(pkg,"group_prefill")
    model = worker.model
    body = model.model.language_model
    original = body._axon_stack
    rows = [r for r in map(json.loads,panel.read_text().splitlines()) if len(r["input_ids"])>=max(widths)+9]
    cases=[]
    for width in widths:
        gc.collect()
        torch.cuda.empty_cache()
        start_mem=torch.cuda.memory_reserved()
        stack=PrefillStack(body,[(4,width)])
        for case,pads in enumerate(((0,1,7,15),(3,12,0,30),(0,0,0,0))):
            seqs=rows[4*case:4*case+4]
            lengths=[width-p for p in pads]
            state=worker.open("rsi-generate",dict(input_ids=[r["input_ids"][:n] for r,n in zip(seqs,lengths,strict=True)],output_tokens=9))
            opts=dict(use_cache=True,logits_to_keep=1)
            def call(active,ids=state.ids,mask=state.mask):
                body._axon_stack=active
                return model(input_ids=ids,attention_mask=mask,**opts)
            samples={"eager":[],"graph":[]}
            start=monotonic();call(stack);torch.cuda.synchronize();setup=monotonic()-start
            for trial in range(11):
                for name in (("eager","graph") if trial%2==0 else ("graph","eager")):
                    torch.cuda.synchronize();t=monotonic()
                    out=call(original if name=="eager" else stack)
                    torch.cuda.synchronize()
                    if trial>=2:
                        samples[name].append(monotonic()-t)
            a,b=call(original),call(stack)
            if not stack.graphs:
                raise ValueError("recurrent prefill graph was never used")
            prefill=divergences(a.logits,b.logits)
            # A different request must not mutate either exported cache.
            call(stack, state.ids.roll(1,0), None if state.mask is None else state.mask.roll(1,0))
            ka,kb=a.past_key_values,b.past_key_values
            drift=[]
            for la,lb in zip(ka.layers,kb.layers,strict=True):
                attrs=("conv_states","recurrent_states") if hasattr(la,"conv_states") else ("keys","values")
                drift.append({n:float((getattr(la,n).float()-getattr(lb,n).float()).norm()/
                                      getattr(la,n).float().norm().clamp_min(1.e-12)) for n in attrs})
            mask=state.mask
            cached=[]
            for step in range(8):
                ids=torch.tensor([[r["input_ids"][n+step]] for r,n in zip(seqs,lengths,strict=True)],device=state.ids.device)
                if mask is not None:
                    mask=torch.cat((mask,torch.ones_like(mask[:,:1])),dim=1)
                a=model(input_ids=ids,attention_mask=mask,past_key_values=ka,**opts)
                b=model(input_ids=ids,attention_mask=mask,past_key_values=kb,**opts)
                cached.append(divergences(a.logits,b.logits))
                ka,kb=a.past_key_values,b.past_key_values
            ratio=median(samples["eager"])/median(samples["graph"])
            peak=max(max(prefill),max(map(max,cached)))
            print(width,lengths,"ratio",ratio,"peak KL",peak,"reserved",torch.cuda.memory_reserved()-start_mem,flush=True)
            cases.append(dict(width=width,lengths=lengths,ids=[r["id"] for r in seqs],prefill_kl=prefill,
                              cached_kl=cached,cache_drift=drift,times=samples,speedup=ratio,
                              reserved_delta=torch.cuda.memory_reserved()-start_mem,first_call_s=setup))
        body._axon_stack=original
        del stack
    return dict(device=torch.cuda.get_device_name(),package=package_hashes(pkg),panel_sha256=digest(panel),cases=cases)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("package","panel","output"):
        p.add_argument(k,type=Path)
    p.add_argument("--widths",nargs="+",type=int,default=[302,308,1024])
    a=p.parse_args()
    a.output.write_text(json.dumps(measure(a.package,a.panel,a.widths),indent=2,allow_nan=False)+"\n")
