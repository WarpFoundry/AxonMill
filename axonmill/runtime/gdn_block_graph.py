"""Capture one BF16 single-token DeltaNet block using stable FLA kernel arguments."""

from importlib.metadata import version

import torch
import torch.nn.functional as F
import triton
from fla.ops.gated_delta_rule.fused_recurrent import (
    fused_recurrent_gated_delta_rule_fwd_kernel,
)


def conv_layout(tensor, batch, channels, taps):
    if tensor.dtype != torch.bfloat16 or tensor.shape != (batch, channels, taps):
        return None
    if batch > 1 and tensor.stride(0) != channels * taps:
        return None
    layout = tensor.stride()[-2:]
    # A singleton batch can inherit an arbitrary outer stride from a
    # prefix view. All programs use batch index zero in that case.
    return layout if layout in ((taps, 1), (1, channels)) else None


def wrap(layer, batches, decoder=None, fused_update=False, direct_recurrent=False, direct_conv=False):
    original = layer.forward
    graphs = {}
    heads = layer.num_v_heads
    key_width = layer.head_k_dim
    value_width = layer.head_v_dim
    decay = -layer.A_log.float().exp()

    def rms(x, gain, eps):
        value = x.float()
        return (
            value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps) * gain
        ).to(x.dtype)

    if decoder is not None:
        input_gain = 1 + decoder.input_layernorm.weight.float()
        output_gain = 1 + decoder.post_attention_layernorm.weight.float()

    def capture(x, state, deferred=False, fuse_norms=False, compact=False):
        batch = x.size(0)
        hidden = x if compact else torch.empty_like(x, memory_format=torch.contiguous_format)
        if direct_recurrent or direct_conv:
            from .gdn_indirect import RequestMemory

        conv_slot = RequestMemory(state.conv_states) if direct_conv else None
        conv = conv_slot.scratch if direct_conv else state.conv_states.contiguous().clone()
        if direct_recurrent:

            memory = RequestMemory(state.recurrent_states)
        else:
            memory = state.recurrent_states.contiguous().to(torch.float32, copy=True)
        q = hidden.new_empty(batch, 1, heads, key_width)
        k = torch.empty_like(q)
        v = hidden.new_empty(batch, 1, heads, value_width)
        beta = hidden.new_empty(batch, 1, heads)
        g = beta.float()
        recurrent = torch.empty_like(v)
        output = torch.empty_like(hidden)
        tile = min(8, triton.next_power_of_2(value_width))

        if fused_update or direct_conv:
            from .gdn_decode_kernels import conv_qkv, gated_rms

            channels = layer.key_dim
            if channels != layer.value_dim or conv.size(-1) != layer.conv_kernel_size:
                raise ValueError("fused update requires equal QKV widths and a complete convolution state")
            packed = hidden.new_empty(batch, 3 * channels)
        if fuse_norms:
            from .norm import _rms
            residual_buffer = torch.empty_like(hidden)
            normalized = torch.empty_like(hidden)
            width = hidden.size(-1)
            def fused_rms(inp, gain, eps):
                _rms[(batch,)](inp, gain, normalized, width, eps, triton.next_power_of_2(width),
                               enable_fp_fusion=False)
                return normalized
        if fused_update or fuse_norms:
            gate_buffer = torch.empty_like(v)
            norm_buffer = torch.empty_like(v)

        if compact:
            from .gdn_decode_kernels import project_gates

            # Triton needs an address while capture is in progress. Give the
            # grouped matvec its final buffer before entering the CUDA graph.
            grouped_output = hidden.new_empty(batch, 1, 3 * channels + layer.value_dim)
            projections = (layer.in_proj_a, layer.in_proj_b)
            if not all(type(op) is torch.nn.Linear and op.bias is None and op.weight.is_contiguous()
                       and op.weight.shape == (heads, width) and op.weight.dtype == x.dtype
                       for op in projections):
                raise ValueError("compact decode requires dense bias-free BF16 decay and beta projections")

        def run():
            x_in = fused_rms(hidden, input_gain, decoder.input_layernorm.eps) if fuse_norms else (
                hidden
                if decoder is None
                else rms(hidden, input_gain, decoder.input_layernorm.eps)
            )
            if compact:
                packed_qkv, packed_z = layer.grouped_decode_inputs(x_in, output=grouped_output)
            elif hasattr(layer, "grouped_decode_inputs"):
                packed_qkv, packed_z = layer.grouped_decode_inputs(x_in)
            else:
                packed_qkv, packed_z = layer.in_proj_qkv(x_in), layer.in_proj_z(x_in)
            qkv = packed_qkv.transpose(1, 2)
            z = packed_z.reshape_as(v)
            if compact:
                project_gates[(heads, batch)](
                    x_in, layer.in_proj_a.weight, layer.in_proj_b.weight, decay, layer.dt_bias,
                    beta, g, width, heads, triton.next_power_of_2(width), enable_fp_fusion=False,
                )
            else:
                beta.copy_(layer.in_proj_b(x_in).sigmoid())
                g.copy_(decay * F.softplus(layer.in_proj_a(x_in).float() + layer.dt_bias))
            if fused_update or direct_conv:
                if not compact:
                    packed.copy_(qkv.reshape_as(packed))
                    if fused_update or fuse_norms:
                        gate_buffer.copy_(z)
                conv_qkv[(triton.cdiv(channels, 128), 3, batch)](
                    packed_qkv if compact else packed, layer.conv1d.weight, conv_slot.slot if direct_conv else conv, q, k, v,
                    channels, layer.conv_kernel_size, *conv.stride(), 128, direct_conv, packed_qkv.stride(0) if compact else 0,
                )
            else:
                mixed = layer.causal_conv1d_update(
                    qkv, conv, layer.conv1d.weight.squeeze(1), None, layer.activation
                ).transpose(1, 2)
                for dest, part in zip(
                    (q, k, v),
                    mixed.split([layer.key_dim, layer.key_dim, layer.value_dim], -1),
                ):
                    dest.copy_(part.reshape_as(dest))
            # Each program owns disjoint value columns. One recurrent step
            # reads those columns before writing them back to the same address.
            if direct_recurrent:
                memory(q, k, v, g, beta, recurrent)
            else:
                fused_recurrent_gated_delta_rule_fwd_kernel[
                    (triton.cdiv(value_width, tile), batch * heads)
                ](
                    q=q,
                    k=k,
                    v=v,
                    g=g,
                    gk=None,
                    gv=None,
                    beta=beta,
                    A_log=None,
                    dt_bias=None,
                    o=recurrent,
                    h0=memory,
                    ht=memory,
                    cu_seqlens=None,
                    scale=key_width**-0.5,
                    T=1,
                    H=heads,
                    HV=heads,
                    K=key_width,
                    V=value_width,
                    BK=triton.next_power_of_2(key_width),
                    BV=tile,
                    IS_BETA_HEADWISE=True,
                    USE_QK_L2NORM_IN_KERNEL=True,
                    APPLY_BETA_SIGMOID=False,
                    ALLOW_NEG_EIGVAL=False,
                    STATE_V_FIRST=False,
                    num_warps=1,
                    num_stages=3,
                )
            if fused_update or fuse_norms:
                gated_rms[(batch * heads,)](
                    recurrent, packed_z if compact else gate_buffer, layer.norm.weight, norm_buffer, value_width,
                    layer.norm.eps, triton.next_power_of_2(value_width), heads,
                    packed_z.stride(0) if compact else 0, enable_fp_fusion=False,
                )
                gated = norm_buffer
            else:
                values = recurrent.float()
                norm = values * torch.rsqrt(
                    values.square().mean(-1, keepdim=True) + layer.norm.eps
                )
                gated = (norm * layer.norm.weight.float() * F.silu(z.float())).to(
                    hidden.dtype
                )
            mixed = layer.out_proj(gated.reshape(batch, 1, -1))
            if decoder is not None:
                residual = torch.add(hidden, mixed, out=residual_buffer) if compact else hidden + mixed
                if fuse_norms:
                    if not compact:
                        residual_buffer.copy_(residual)
                    mlp_input = fused_rms(residual_buffer, output_gain, decoder.post_attention_layernorm.eps)
                else:
                    mlp_input = rms(residual, output_gain, decoder.post_attention_layernorm.eps)
                if compact:
                    torch.add(residual, decoder.mlp(mlp_input), out=output)
                    return
                mixed = residual + decoder.mlp(mlp_input)
            output.copy_(mixed)

        if not compact:
            hidden.copy_(x)
        if deferred:
            # The caller records several blocks in one graph. The closure owns
            # every static tensor used by its kernels and starts on scratch state.
            return run, hidden, output, memory, conv_slot
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        # Keep every captured external allocation alive for the graph lifetime.
        keep = (q, k, v, beta, g, recurrent)
        if fused_update or direct_conv:
            keep += (packed,)
        if fused_update:
            keep += (gate_buffer, norm_buffer)
        return graph, hidden, conv, memory, output, keep, conv_slot

    def replay(hidden_states, cache_params, attention_mask):
        x = hidden_states
        batch = x.size(0)
        if (
            x.size(1) != 1
            or batch not in batches
            or attention_mask is not None
            or cache_params is None
            or not cache_params.has_previous_state(layer.layer_idx)
        ):
            return None
        state = cache_params.layers[layer.layer_idx]
        if state.recurrent_states.shape != (
            batch,
            heads,
            key_width,
            value_width,
        ) or state.recurrent_states.dtype not in (torch.bfloat16, torch.float32):
            return None
        if direct_recurrent and not state.recurrent_states.is_contiguous():
            return None
        key = (batch, state.recurrent_states.dtype) if direct_recurrent else batch
        if direct_conv:
            layout = conv_layout(state.conv_states, batch, layer.key_dim * 3, layer.conv_kernel_size)
            if layout is None:
                return None
            key = (key, layout)
        if key not in graphs:
            graphs[key] = capture(x, state)
            if layer.layer_idx == 0:
                print(f"DeltaNet block graph captured for batch {batch}", flush=True)
        graph, hidden, conv, memory, output, _, conv_slot = graphs[key]
        hidden.copy_(x)
        if direct_conv:
            conv_slot.select(state.conv_states)
        else:
            conv.copy_(state.conv_states)
        if direct_recurrent:
            memory.select(state.recurrent_states)
        else:
            memory.copy_(state.recurrent_states)
        graph.replay()
        if not direct_conv:
            state.conv_states.copy_(conv)
        if not direct_recurrent:
            state.recurrent_states.copy_(memory)
        return output.clone()

    if decoder is None:

        def forward(hidden_states, cache_params=None, attention_mask=None):
            result = replay(hidden_states, cache_params, attention_mask)
            if result is not None:
                return result
            return original(
                hidden_states, cache_params=cache_params, attention_mask=attention_mask
            )

        return forward

    original_decoder = decoder.forward

    def run_decoder(
        hidden_states,
        position_embeddings,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        **kwargs,
    ):
        result = replay(hidden_states, past_key_values, attention_mask)
        if result is not None:
            return result
        return original_decoder(
            hidden_states,
            position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            **kwargs,
        )

    if direct_conv and direct_recurrent:
        decoder._axon_build_decode_block = capture
    return run_decoder


def bind(model, root, stage):
    if version("flash-linear-attention") != "0.5.2":
        raise ValueError("the recurrent kernel ABI was validated for FLA 0.5.2")
    count = 0
    decoder_classes = stage.get("decoder_classes", [])
    for module in list(model.modules()):
        decoder = None
        if decoder_classes:
            if (
                type(module).__name__ not in decoder_classes
                or module.layer_type != "linear_attention"
            ):
                continue
            decoder = module
            layer = decoder.linear_attn
        else:
            layer = module
        if type(layer).__name__ not in stage["classes"]:
            continue
        projection = layer.in_proj_qkv
        weight = getattr(projection, "decode_weight", None)
        if weight is None:
            weight = getattr(projection, "weight", None)
        supported_projection = weight is not None and weight.dtype == torch.bfloat16
        if getattr(projection, "decode", None) == "fp8-graph-mm":
            supported_projection = projection.w.dtype == torch.float8_e4m3fn
        if (
            layer.num_k_heads != layer.num_v_heads
            or not supported_projection
            or layer.conv1d.bias is not None
            or type(layer.norm).__name__ != "FusedRMSNormGated"
            or layer.norm.activation not in ("silu", "swish")
            or layer.norm.bias is not None
            or layer.causal_conv1d_update.__name__ != "torch_causal_conv1d_update"
        ):
            raise ValueError(
                "incompatible DeltaNet convolution, recurrent state or gated normalization"
            )
        module.forward = wrap(layer, frozenset(stage["batches"]), decoder,
                              stage.get("fused_update", False), stage.get("direct_recurrent", False),
                              stage.get("direct_conv", False))
        count += 1
    if not count:
        raise ValueError("no compatible cached DeltaNet blocks")
    return dict(
        operator="gdn-block-graph", bound_layers=count, batches=stage["batches"]
    )
