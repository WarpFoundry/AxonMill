"""Replay the stateless projections and convolution update before cached GDN decode."""

import torch
from torch.nn import functional as F


def wrap(layer, batches):
    eager = layer.forward
    graphs = {}

    def project(x, conv):
        qkv = layer.in_proj_qkv(x).transpose(1, 2)
        z = layer.in_proj_z(x)
        b = layer.in_proj_b(x)
        a = layer.in_proj_a(x)
        qkv = layer.causal_conv1d_update(
            qkv, conv, layer.conv1d.weight.squeeze(1), layer.conv1d.bias, layer.activation
        )
        g = -layer.A_log.float().exp() * F.softplus(a.float() + layer.dt_bias)
        return qkv.transpose(1, 2), z, b.sigmoid(), g

    def capture(x, state):
        buf = x.clone()
        conv = state.clone()
        outputs = tuple(t.contiguous().clone() for t in project(buf, conv))

        def fill_outputs():
            # All captured temporaries die before capture ends. FLA receives stable
            # buffers allocated from the worker's fixed pool before capture.
            for dst, value in zip(outputs, project(buf, conv)):
                dst.copy_(value)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fill_outputs()
        return graph, buf, conv, outputs

    def forward(hidden_states, cache_params=None, attention_mask=None):
        x = hidden_states
        batch, length = x.shape[:2]
        if (
            length != 1 or batch not in batches or cache_params is None
            or attention_mask is not None or not cache_params.has_previous_state(layer.layer_idx)
        ):
            return eager(x, cache_params=cache_params, attention_mask=attention_mask)

        state = cache_params.layers[layer.layer_idx]
        if batch not in graphs:
            graphs[batch] = capture(x, state.conv_states)
        graph, buf, conv, outputs = graphs[batch]
        buf.copy_(x)
        conv.copy_(state.conv_states)
        graph.replay()
        state.conv_states.copy_(conv)

        qkv, z, beta, g = outputs
        q, k, v = qkv.split([layer.key_dim, layer.key_dim, layer.value_dim], dim=-1)
        q = q.reshape(batch, 1, -1, layer.head_k_dim)
        k = k.reshape(batch, 1, -1, layer.head_k_dim)
        v = v.reshape(batch, 1, -1, layer.head_v_dim)
        out, updated = layer.recurrent_gated_delta_rule(
            q, k, v, g=g, beta=beta, initial_state=state.recurrent_states,
            output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
        cache_params.update_recurrent_state(updated, layer.layer_idx)
        out = layer.norm(out.reshape(-1, layer.head_v_dim), z.reshape(-1, layer.head_v_dim))
        return layer.out_proj(out.reshape(batch, 1, -1))

    return forward


def bind(model, root, stage):
    batches = frozenset(stage["batches"])
    count = 0
    for layer in model.modules():
        if type(layer).__name__ not in stage["classes"]:
            continue
        if (
            layer.num_k_heads != layer.num_v_heads
            or layer.in_proj_qkv.weight.dtype != torch.bfloat16
            or getattr(layer.causal_conv1d_update, "__name__", "") != "torch_causal_conv1d_update"
        ):
            continue
        layer.forward = wrap(layer, batches)
        count += 1
    if not count:
        raise ValueError("no compatible BF16 DeltaNet block with the PyTorch convolution update")
    return {"operator": "gdn-decode-input-graph", "bound_layers": count, "batches": sorted(batches)}
