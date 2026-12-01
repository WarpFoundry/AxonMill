"""Graph-replay the two shape-stable halves of a cached gated attention layer."""

import torch


def wrap(decoder, batches):
    original = decoder.forward
    attn = decoder.self_attn
    scope = type(attn).forward.__globals__
    rotate = scope["apply_rotary_pos_emb"]
    interface = scope["ALL_ATTENTION_FUNCTIONS"].get_interface("sdpa", scope["eager_attention_forward"])
    graphs = {}
    gains = {norm: (1 + norm.weight.float()) for norm in
             (decoder.input_layernorm, decoder.post_attention_layernorm, attn.q_norm, attn.k_norm)}

    def rms(x, norm):
        # Captured intermediates have no driver-inspectable physical pointer
        # until replay under the worker's private cudaMallocAsync allocator.
        value = x.float()
        return (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + norm.eps)
                * gains[norm]).to(x.dtype)

    def capture(x, embeddings):
        hidden = x.contiguous().clone()
        cos, sin = (t.contiguous().clone() for t in embeddings)
        batch = x.size(0)
        dim = attn.head_dim

        def front():
            h = rms(hidden, decoder.input_layernorm)
            halves = attn.q_proj(h).reshape(batch, 1, -1, 2 * dim).chunk(2, dim=-1)
            q = rms(halves[0], attn.q_norm).transpose(1, 2)
            k = rms(attn.k_proj(h).view(batch, 1, -1, dim), attn.k_norm).transpose(1, 2)
            v = attn.v_proj(h).view(batch, 1, -1, dim).transpose(1, 2)
            q, k = rotate(q, k, cos, sin)
            return q, k, v, halves[1].reshape(batch, 1, -1).sigmoid()

        # The private async allocator requires graph outputs consumed by Python
        # or another graph to live in external buffers allocated before capture.
        q, k, v, gate = (t.contiguous().clone() for t in front())
        mixed = torch.zeros_like(gate)
        result = torch.empty_like(hidden)
        def back(gate):
            residual = hidden + attn.o_proj(mixed * gate)
            return residual + decoder.mlp(rms(residual, decoder.post_attention_layernorm))

        def before():
            for target, source in zip((q, k, v, gate), front()):
                target.copy_(source)

        def after():
            result.copy_(back(gate))

        before()
        after()
        first, last = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(first):
            before()
        with torch.cuda.graph(last):
            after()
        return hidden, cos, sin, mixed, q, k, v, gate, result, first, last

    def forward(hidden_states, position_embeddings, attention_mask=None, position_ids=None,
                past_key_values=None, **kwargs):
        x = hidden_states
        if (x.size(1) != 1 or x.size(0) not in batches or past_key_values is None
                or type(past_key_values.layers[attn.layer_idx]).__name__ != "DynamicLayer"
                or not past_key_values.layers[attn.layer_idx].is_initialized
                or attn.config._attn_implementation != "sdpa" or attn.training
                or kwargs.get("output_attentions")):
            return original(x, position_embeddings, attention_mask=attention_mask, position_ids=position_ids,
                            past_key_values=past_key_values, **kwargs)
        key = (x.size(0), tuple(position_embeddings[0].shape))
        if key not in graphs:
            graphs[key] = capture(x, position_embeddings)
        hidden, cos, sin, mixed, q, k, v, gate, out, first, last = graphs[key]
        hidden.copy_(x)
        cos.copy_(position_embeddings[0])
        sin.copy_(position_embeddings[1])
        first.replay()
        keys, values = past_key_values.update(k, v, attn.layer_idx)
        attended, _ = interface(attn, q, keys, values, attention_mask, dropout=0.0,
                                scaling=attn.scaling, position_ids=position_ids, **kwargs)
        mixed.copy_(attended.reshape_as(mixed))
        last.replay()
        return out.clone()
    return forward


def bind(model, root, stage):
    count = 0
    for module in model.modules():
        if (type(module).__name__ == stage["decoder"] and module.layer_type == "full_attention"
                and type(module.self_attn).__name__ == stage["attention"]):
            module.forward = wrap(module, frozenset(stage["batches"]))
            count += 1
    if not count:
        raise ValueError("no compatible gated full-attention decoder layers")
    return dict(operator="cached-attention-graphs", bound_layers=count, batches=stage["batches"])
