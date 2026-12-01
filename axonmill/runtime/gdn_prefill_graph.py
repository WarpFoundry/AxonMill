"""Replay a short, fresh linear-attention decoder block in a bounded CUDA graph."""

import torch
import triton
from torch.nn import functional as F

from .fp8 import _encode, _swiglu_encode
from .norm import _rms


def wrap(decoder, width):
    original = decoder.forward
    layer = decoder.linear_attn
    layer_idx = layer.layer_idx
    captured = None

    def capture(x):
        static = x.new_zeros(1, width, x.shape[-1])
        static[:, -x.size(1):].copy_(x)
        decay = -layer.A_log.float().exp()
        hidden = torch.empty_like(static)
        gain_in = 1 + decoder.input_layernorm.weight.float()
        gain_post = 1 + decoder.post_attention_layernorm.weight.float()
        mlp = decoder.mlp
        qkv = x.new_empty(1, width, layer.in_proj_qkv.out_features)
        z = x.new_empty(1, width, layer.value_dim)
        core = torch.zeros_like(z)
        beta = x.new_empty(1, width, layer.num_v_heads)
        gate = beta.float()
        y = torch.empty_like(static)

        def fp8_buffer(cols):
            return torch.empty((width, cols), device=x.device, dtype=torch.float8_e4m3fn)

        a = fp8_buffer(hidden.size(-1))
        attn_input = fp8_buffer(layer.value_dim)
        gated = torch.empty_like(z)
        pair = x.new_empty(1, width, mlp.gate_up.out_features)
        mid = fp8_buffer(mlp.down_proj.in_features)
        residual = torch.empty_like(static)

        def rms(inp, gain, eps):
            cols = inp.size(-1)
            _rms[(width,)](inp, gain, hidden, cols, eps, triton.next_power_of_2(cols),
                           enable_fp_fusion=False)

        def encode(inp, dest):
            n = dest.numel()
            _encode[(triton.cdiv(n, 512),)](inp, dest.view(torch.uint8), n, n, 512)

        def project(op, encoded):
            return op.project_encoded(encoded, width, (1, width), x.dtype)

        def front():
            rms(static, gain_in, decoder.input_layernorm.eps)
            encode(hidden, a)
            qkv.copy_(project(layer.in_proj_qkv, a))
            z.copy_(project(layer.in_proj_z, a))
            beta.copy_(layer.in_proj_b(hidden).sigmoid())
            gate.copy_(decay * F.softplus(layer.in_proj_a(hidden).float() + layer.dt_bias))

        def back():
            values = core.view(-1, layer.head_v_dim).float()
            normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + layer.norm.eps)
            activation = normalized * layer.norm.weight.float() * F.silu(z.view_as(values).float())
            gated.copy_(activation.view_as(gated))
            encode(gated, attn_input)
            residual.copy_(static + project(layer.out_proj, attn_input))
            rms(residual, gain_post, decoder.post_attention_layernorm.eps)
            encode(hidden, a)
            pair.copy_(project(mlp.gate_up, a))
            cols = mid.size(1)
            _swiglu_encode[(width, triton.cdiv(cols, 256))](
                pair, mid.view(torch.uint8), width, cols, 256
            )
            y.copy_(residual + project(mlp.down_proj, mid))

        # Triton's driver inspects pointers during capture. Every tensor passed
        # to a Triton launch has a physical address before either graph starts.
        front()
        back()
        before = torch.cuda.CUDAGraph()
        after = torch.cuda.CUDAGraph()
        with torch.cuda.graph(before):
            front()
        with torch.cuda.graph(after):
            back()
        # The callables keep every external scratch allocation alive.
        return static, qkv, beta, gate, core, y, before, after, (front, back)

    def forward(
        hidden_states,
        position_embeddings,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        **kwargs,
    ):
        nonlocal captured
        x = hidden_states
        length = x.size(1)
        if (
            x.size(0) != 1
            or not width // 2 <= length <= width
            or attention_mask is not None
            or past_key_values is None
            or past_key_values.has_previous_state(layer_idx)
        ):
            return original(
                x,
                position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                **kwargs,
            )

        if captured is None:
            captured = capture(x)
        static, qkv, beta, gate, core, output, before, after, _ = captured
        static[:, :width - length].zero_()
        static[:, -length:].copy_(x)
        before.replay()
        real = qkv[:, -length:].transpose(1, 2)
        conv = real[:, :, -layer.conv_kernel_size:]
        q, k, v = layer.qkv_prefill(real, layer.conv1d.weight)
        actual_shape = (1, length, -1, layer.head_k_dim)
        # Only real tokens enter recurrence. The other two regions consist of
        # tokenwise operations and bias-free causal convolution with a zero prefix.
        result, state = layer.chunk_gated_delta_rule(
            q[:, -length:].view(actual_shape),
            k[:, -length:].view(actual_shape),
            v[:, -length:].view(1, length, -1, layer.head_v_dim),
            g=gate[:, -length:], beta=beta[:, -length:],
            initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
        past_key_values.update_conv_state(conv.clone(), layer_idx)
        past_key_values.update_recurrent_state(state, layer_idx)
        core[:, -length:].copy_(result.reshape_as(core[:, -length:]))
        after.replay()
        return output[:, -length:].clone()

    return forward


def bind(model, root, stage):
    width = stage["prefill_width"]
    count = 0
    for decoder in model.modules():
        if (
            type(decoder).__name__ not in stage["decoder_classes"]
            or decoder.layer_type != "linear_attention"
        ):
            continue
        layer = decoder.linear_attn
        inputs = (layer.in_proj_qkv, layer.in_proj_z, layer.in_proj_a, layer.in_proj_b)
        if (
            type(layer).__name__ not in stage["classes"]
            or not hasattr(layer, "qkv_prefill")
            or not hasattr(decoder.mlp, "gate_up")
            or any(not hasattr(p, "project_encoded") for p in (
                layer.in_proj_qkv, layer.in_proj_z, layer.out_proj,
                decoder.mlp.gate_up, decoder.mlp.down_proj
            ))
            or type(layer.norm).__name__ != "FusedRMSNormGated"
            or layer.norm.bias is not None
            or layer.norm.activation not in ("swish", "silu")
            or layer.conv1d.bias is not None
            or any(getattr(p, "bias", None) is not None for p in inputs)
        ):
            raise ValueError("prefill padding requires a verified bias-free DeltaNet")
        decoder.forward = wrap(decoder, width)
        count += 1
    if not count:
        raise ValueError("no compatible linear-attention decoder layers")
    return dict(operator="bucketed-prefill-graph", width=width, bound_layers=count)
