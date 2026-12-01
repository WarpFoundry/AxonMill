"""Replay a short, fresh linear-attention decoder block in a bounded CUDA graph."""

import torch
import triton
from torch.nn import functional as F

from .fp8 import _encode, _swiglu_encode
from .norm import _rms


def wrap(decoder, width, capture_recurrence=False, minimum=None):
    minimum = width // 2 if minimum is None else minimum
    original = decoder.forward
    layer = decoder.linear_attn
    layer_idx = layer.layer_idx
    captured = None
    decay = -layer.A_log.float().exp()

    def capture(x):
        dtype = x.dtype
        static = x.new_zeros(1, width, x.shape[-1])
        section = slice(0, x.size(1)) if capture_recurrence else slice(-x.size(1), None)
        static[:, section].copy_(x)
        hidden = torch.empty_like(static)
        gain_in = 1 + decoder.input_layernorm.weight.float()
        gain_post = 1 + decoder.post_attention_layernorm.weight.float()
        mlp = decoder.mlp
        qkv = x.new_empty(1, width, layer.in_proj_qkv.out_features)
        z = x.new_empty(1, width, layer.value_dim)
        y = torch.empty_like(static)

        def fp8_buffer(cols):
            return torch.empty((width, cols), device=x.device, dtype=torch.float8_e4m3fn)

        a = fp8_buffer(hidden.size(-1))
        attn_input = fp8_buffer(layer.value_dim)
        gated = torch.zeros_like(z)
        pair = x.new_empty(1, width, mlp.gate_up.out_features)
        mid = fp8_buffer(mlp.down_proj.in_features)
        residual = torch.empty_like(static)

        def rms(inp, gain, eps):
            cols = inp.size(-1)
            _rms[(width,)](
                inp, gain, hidden, cols, eps, triton.next_power_of_2(cols),
                enable_fp_fusion=False,
            )

        def encode(inp, dest):
            n = dest.numel()
            _encode[(triton.cdiv(n, 512),)](inp, dest.view(torch.uint8), n, n, 512)

        def project(op, encoded):
            return op.project_encoded(encoded, width, (1, width), dtype)

        def front():
            rms(static, gain_in, decoder.input_layernorm.eps)
            encode(hidden, a)
            if hasattr(layer, "joint_prefill"):
                merged = project(layer.joint_prefill, a)
                q, gate = merged.split(layer.joint_prefill.widths, -1)
                qkv.copy_(q)
                z.copy_(gate)
            else:
                qkv.copy_(project(layer.in_proj_qkv, a))
                z.copy_(project(layer.in_proj_z, a))

        def back():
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
        middle = None
        if capture_recurrence:
            from .gdn_prefill_middle import PrefixRecurrence

            middle = PrefixRecurrence(layer, qkv, z, gated)

        def finish():
            if middle is not None:
                middle.run()
            back()

        front()
        finish()
        before = torch.cuda.CUDAGraph()
        after = torch.cuda.CUDAGraph()
        with torch.cuda.graph(before):
            front()
        with torch.cuda.graph(after):
            finish()
        # The callables keep every external scratch allocation alive.
        return static, hidden, qkv, z, gated, y, before, after, middle, (front, finish)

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
            or not minimum <= length <= width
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
        static, hidden, qkv, z, gated, output, before, after, middle, _ = captured
        if middle is not None:
            static[:, :length].copy_(x)
            before.replay()
            # Evaluate the two BF16 projections with the real row count. The
            # native recurrence reads only [0, length) from the padded buffers.
            actual = hidden[:, :length]
            middle.beta[:length].copy_(layer.in_proj_b(actual).sigmoid()[0])
            middle.gate[:length].copy_((decay * F.softplus(layer.in_proj_a(actual).float() + layer.dt_bias))[0])
            middle.offsets[1:].fill_(length)
            after.replay()
            conv = qkv[:, length - layer.conv_kernel_size:length].transpose(1, 2)
            past_key_values.update_conv_state(conv.clone(), layer_idx)
            past_key_values.update_recurrent_state(middle.state.transpose(-2, -1).contiguous(), layer_idx)
            return output[:, :length].clone()
        static[:, :width - length].zero_()
        static[:, -length:].copy_(x)
        before.replay()
        real = qkv[:, -length:].transpose(1, 2)
        conv = real[:, :, -layer.conv_kernel_size:]
        q, k, v = layer.qkv_prefill(real, layer.conv1d.weight)
        # BF16 GEMM dispatch and rounding depend on row count. Tiny changes to
        # the decay gates propagate through recurrence and subsequent FP8 casts.
        real_hidden = hidden[:, -length:]
        beta = layer.in_proj_b(real_hidden).sigmoid()
        gate = decay * F.softplus(layer.in_proj_a(real_hidden).float() + layer.dt_bias)
        actual_shape = (1, length, -1, layer.head_k_dim)
        # Only real tokens enter convolution, recurrence and the request cache.
        # The captured projections and normalization operate independently per row.
        result, state = layer.chunk_gated_delta_rule(
            q.view(actual_shape),
            k.view(actual_shape),
            v.view(1, length, -1, layer.head_v_dim),
            g=gate,
            beta=beta,
            initial_state=None,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        past_key_values.update_conv_state(conv.clone(), layer_idx)
        past_key_values.update_recurrent_state(state, layer_idx)
        norm = layer.norm(
            result.reshape(-1, layer.head_v_dim), z[:, -length:].reshape(-1, layer.head_v_dim)
        )
        gated[:, -length:].copy_(norm.reshape_as(gated[:, -length:]))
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
        widths = stage.get("prefill_widths", [width])
        lower = [width // 2, *(w + 1 for w in widths[:-1])]
        for start, end in reversed(list(zip(lower, widths))):
            decoder.forward = wrap(decoder, end, stage.get("capture_recurrence", False), start)
        count += 1
    if not count:
        raise ValueError("no compatible linear-attention decoder layers")
    return dict(operator="bucketed-prefill-graph", width=width, bound_layers=count)
