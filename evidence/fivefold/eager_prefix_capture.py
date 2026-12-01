"""Capture the ordinary decoder calls during a real prefill and verify owned request caches."""

import argparse
import gc
import json
import importlib
from unittest.mock import patch
from pathlib import Path
from statistics import median
from time import monotonic

import torch
from transformers.cache_utils import DynamicCache

from axonmill.package import package_hashes
from axonmill.source import digest
from .exact_bank import load_worker
from .batch_prefix_parity import divergences


def owned_cache(source, config):
    cache = DynamicCache(config=config)
    for i, layer in enumerate(source.layers):
        if hasattr(layer, "conv_states"):
            cache.update_conv_state(layer.conv_states.clone(),i)
            cache.update_recurrent_state(layer.recurrent_states.clone(),i)
        else:
            cache.update(layer.keys.clone(),layer.values.clone(),i)
    return cache


def errors(a,b):
    result = []
    for u,v in zip(a.layers,b.layers,strict=True):
        keys = ("conv_states","recurrent_states") if hasattr(u, "conv_states") else ("keys","values")
        for key in keys:
            x,y = getattr(u,key),getattr(v,key)
            if x.shape != y.shape:
                raise ValueError("cache shape mismatch")
            result.append((x.float()-y.float()).norm()/x.float().norm().clamp_min(1.e-9))
    return torch.stack(result).max().item()


class Capture:
    def __init__(self, worker, state):
        self.model = worker.model
        self.body = self.model.model.language_model
        self.graph = torch.cuda.CUDAGraph()
        manager = None
        self.inputs = []
        def retain(layer, args, kwargs):
            self.inputs.append({key: value for key, value in kwargs.items() if key != "hidden_states"})

        varlen = importlib.import_module(type(worker).__module__.rsplit(".", 1)[0] + ".varlen_attention")
        left_padding = varlen.left_padding
        def pinned_layout(mask):
            layout = left_padding(mask)
            self.inputs.append(layout)
            return layout

        def start(module,args,kwargs):
            nonlocal manager
            self.hidden = args[0] if args else kwargs["hidden_states"]
            manager = torch.cuda.graph(self.graph)
            manager.__enter__()
        def stop(module,args,output):
            nonlocal manager
            self.last = output
            manager.__exit__(None,None,None)
            manager=None
        def run():
            return self.model(input_ids=state.ids,attention_mask=state.mask,use_cache=True,**worker.last_logits)
        run()
        pins = [layer.register_forward_pre_hook(retain, with_kwargs=True) for layer in self.body.layers]
        a = self.body.layers[0].register_forward_pre_hook(start,with_kwargs=True)
        b = self.body.layers[-1].register_forward_hook(stop)
        try:
            with patch.object(varlen, "left_padding", pinned_layout):
                response = run()
            self.saved = response.past_key_values
        finally:
            for handle in pins:
                handle.remove()
            a.remove()
            b.remove()
            if manager is not None:
                import sys
                exc = sys.exc_info()
                try:
                    manager.__exit__(*exc)
                except RuntimeError:
                    if exc[0] is None:
                        raise
        if not isinstance(self.last,torch.Tensor):
            raise ValueError("unexpected terminal hidden state")

    def replay(self,ids):
        self.hidden.copy_(self.body.embed_tokens(ids))
        self.graph.replay()
        logits = self.model.lm_head(self.body.norm(self.last[:, -1:]))
        return logits,owned_cache(self.saved,self.body.config)


@torch.inference_mode()
def study(run, recipe):
    package = run/"packages"/recipe
    worker = load_worker(package,"native_capture")
    src = run/"fidelity-panels"/"confirm-agent.jsonl"
    records = [row for row in map(json.loads,src.read_text().splitlines()) if len(row["input_ids"])>=1040][:12]
    cases={}
    for width in (302,1024):
        lengths=[width,width-2,width-9,width-5]
        prompts=lambda group:[r["input_ids"][:n] for r,n in zip(group,lengths,strict=True)]
        groups=[records[i:i+4] for i in (0,4,8)]
        states=[worker.open("rsi-generate",dict(input_ids=prompts(rows),output_tokens=9)) for rows in groups]
        def eager(state):
            reply=worker.model(input_ids=state.ids,attention_mask=state.mask,use_cache=True,**worker.last_logits)
            return reply.logits,reply.past_key_values
        t=monotonic()
        graph=Capture(worker,states[0])
        torch.cuda.synchronize()
        setup=monotonic()-t
        times={"eager":[],"graph":[]}
        fidelity=[]
        for j,(rows,state) in enumerate(zip(groups,states,strict=True)):
            logits,cache=eager(state)
            result,owned=graph.replay(state.ids)
            cache_error=errors(cache,owned)
            first=divergences(logits,result)
            # Reusing the graph for an unrelated prompt must leave returned caches intact.
            graph.replay(states[(j+1)%len(states)].ids)
            after=errors(cache,owned)
            mask=state.mask
            cached=[]
            for step in range(8):
                ids=torch.tensor([[row["input_ids"][n+step]] for row,n in zip(rows,lengths,strict=True)],device="cuda")
                mask=torch.cat([mask,torch.ones_like(mask[:,:1])],1)
                logits, result=(worker.model(input_ids=ids,attention_mask=mask,past_key_values=c,use_cache=True,
                                             **worker.last_logits).logits for c in (cache,owned))
                cached.append(divergences(logits,result))
            fidelity.append(dict(ids=[r["id"] for r in rows],first=first,cached=cached,cache_rms=cache_error,
                                 cache_rms_after_reuse=after))
        for it in range(12):
            state=states[it%3]
            for role in (times if it%2==0 else reversed(times)):
                torch.cuda.synchronize()
                t=monotonic()
                obj=eager(state) if role=="eager" else graph.replay(state.ids)
                torch.cuda.synchronize()
                if it>=3:
                    times[role].append((monotonic()-t)*1000)
                del obj
        cases[str(width)]=dict(lengths=lengths,setup_s=setup,ms=times,ratio=median(times["eager"])/median(times["graph"]),
                               fidelity=fidelity)
        print(width,cases[str(width)]["ratio"],max(r["cache_rms"] for r in fidelity),
              max(max(max(x) for x in r["cached"]) for r in fidelity),flush=True)
        del graph
        gc.collect()
        torch.cuda.empty_cache()
    return dict(package=package_hashes(package),panel=digest(src),cases=cases,device=torch.cuda.get_device_name())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("candidate")
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(study(a.run,a.candidate),indent=2,allow_nan=False)+"\n")
