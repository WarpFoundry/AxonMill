"""Capture consecutive recurrent decoder blocks with their deployed operators at exact prefill widths."""

from itertools import groupby

import torch
from transformers.cache_utils import DynamicCache


class RecurrentRun:
    def __init__(self, body, indices, x, mask, pool):
        self.indices = indices
        self.hidden = torch.empty_like(x)
        self.hidden.copy_(x)
        self.mask = None if mask is None else mask.clone()
        staging = DynamicCache(config=body.config)
        def forward():
            value = self.hidden
            for i in indices:
                staging.layers[i].has_previous_state = False
                value = body.layers[i](value, position_embeddings=None, attention_mask=self.mask,
                                       past_key_values=staging,use_cache=True)
            return value

        forward()
        self.staging = staging
        self.banks = []
        for attr in ("conv_states", "recurrent_states"):
            # The cache implementation initializes its state dtype from the convolution.
            # Keep that dtype and give each request a private clone of each geometry.
            layouts = {}
            for i in indices:
                tensor = getattr(staging.layers[i],attr)
                layouts.setdefault((tensor.shape,tensor.dtype),[]).append(i)
            for (shape,dtype), members in layouts.items():
                bank = torch.empty((len(members),*shape),dtype=dtype,device=x.device)
                for i,view in zip(members,bank.unbind(),strict=True):
                    setattr(staging.layers[i],attr,view)
                self.banks.append((attr,members,bank))
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,pool=pool):
            self.output = forward()

    def replay(self,x,mask,cache):
        self.hidden.copy_(x)
        if self.mask is not None:
            self.mask.copy_(mask)
        self.graph.replay()
        for attr,members,bank in self.banks:
            for i,view in zip(members,bank.clone().unbind(),strict=True):
                target = cache.layers[i]
                setattr(target,attr,view)
                if attr == "conv_states":
                    target.dtype,target.device = view.dtype,view.device
                    target.max_batch_size,target.conv_kernel_size = view.size(0),view.size(-1)
                    target.has_previous_state = target.is_conv_states_initialized = True
                else:
                    target.is_recurrent_states_initialized = True
        return self.output


class PrefillStack:
    def __init__(self,body,shapes):
        self.body,self.original = body,body._axon_stack
        self.batches = self.original.batches
        self.shapes = set(map(tuple,shapes))
        self.parts = [(kind,list(indices)) for kind,indices in
                      groupby(range(len(body.layers)),lambda i:body.layers[i].layer_type)]
        self.graphs = {}

    def __call__(self,x,embeddings,mask,linear_mask,cache,use_cache,kwargs):
        if (tuple(x.shape[:2]) not in self.shapes or x.dtype != torch.bfloat16 or not use_cache or kwargs
                or type(cache) is not DynamicCache or cache.get_seq_length() or self.body.training
                or torch.is_grad_enabled()):
            return self.original(x,embeddings,mask,linear_mask,cache,use_cache,kwargs)
        key = (*x.shape[:2],None if linear_mask is None else linear_mask.dtype)
        graphs,pool = self.graphs.setdefault(key,({},None))
        for kind,indices in self.parts:
            if kind == "linear_attention":
                i = indices[0]
                if i not in graphs:
                    graphs[i] = RecurrentRun(self.body,indices,x,linear_mask,pool)
                    if pool is None:
                        pool = graphs[i].graph.pool()
                        self.graphs[key] = (graphs,pool)
                x = graphs[i].replay(x,linear_mask,cache)
            else:
                for i in indices:
                    x = self.body.layers[i](x,position_embeddings=embeddings,attention_mask=mask,
                                            past_key_values=cache,use_cache=use_cache)
        return x

