"""Capture cached GDN steps with all device buffers owned by the fixed pool."""

from importlib.metadata import version

import torch
import triton

from .gdn_decode_kernels import conv_qkv


def supports(layer):
    return (
        getattr(getattr(layer, "causal_conv1d_update", None), "__name__", None) == "torch_causal_conv1d_update"
        and getattr(getattr(layer, "recurrent_gated_delta_rule", None), "__module__", None)
        == "fla.ops.gated_delta_rule.fused_recurrent"
        and type(layer.norm).__module__ == "fla.modules.fused_norm_gate"
        and version("fla-core") == "0.5.2"
        and layer.activation in ("silu", "swish")
        and layer.num_v_heads % layer.num_k_heads == 0
        and layer.head_v_dim <= 512
        and layer.norm.bias is None
        and layer.conv1d.bias is None
        and layer.conv1d.weight.is_contiguous()
        and layer.in_proj_a.bias is None
        and layer.in_proj_b.bias is None
    )


class Scratch:
    """One scratch set per geometry in this serial model worker, never per request."""

    def __init__(self, layer, x, state_dtype):
        batch = x.shape[0]
        keys, heads = layer.num_k_heads, layer.num_v_heads
        self.input = torch.empty_like(x, memory_format=torch.contiguous_format)
        self.conv = x.new_empty(batch, layer.conv_dim, layer.conv_kernel_size)
        self.state = x.new_empty(
            batch, heads, layer.head_k_dim, layer.head_v_dim, dtype=state_dtype
        )
        self.next_state = torch.empty_like(self.state, dtype=torch.float32)
        self.packed = x.new_empty(batch, layer.paired.out_features)
        self.q = x.new_empty(batch, keys, layer.head_k_dim)
        self.k = torch.empty_like(self.q)
        self.q_heads = x.new_empty(batch, heads, layer.head_k_dim)
        self.k_heads = torch.empty_like(self.q_heads)
        self.v = x.new_empty(batch, heads, layer.head_v_dim)
        self.z = torch.empty_like(self.v)
        self.rstd = x.new_empty(batch * heads, dtype=torch.float32)
        self.core = torch.empty_like(self.v)
        self.gated = torch.empty_like(self.v)
        self.a = x.new_empty(batch, heads)
        self.beta = torch.empty_like(self.a)
        self.g = x.new_empty(batch, heads, dtype=torch.float32)


class FixedStep:
    def __init__(self, layer, scratch):
        from fla.modules.fused_norm_gate import layer_norm_gated_fwd_kernel
        from fla.ops.gated_delta_rule.fused_recurrent import (
            fused_recurrent_gated_delta_rule_fwd_kernel,
        )

        self.scratch = scratch
        inp, conv, state = scratch.input, scratch.conv, scratch.state
        batch = inp.size(0)
        keys, heads = layer.num_k_heads, layer.num_v_heads
        kd, vd = layer.head_k_dim, layer.head_v_dim
        taps = layer.conv_kernel_size
        self.output = out = torch.empty_like(inp)
        packed = scratch.packed
        z = packed[:, layer.conv_dim :]
        q, k, v = scratch.q, scratch.k, scratch.v
        core, gated = scratch.core, scratch.gated
        a, beta, g = scratch.a, scratch.beta, scratch.g
        self.decay = -layer.A_log.float().exp()
        tile = min(8, triton.next_power_of_2(vd))

        def run():
            layer.paired.small_into(inp, packed)
            matrix = inp.view(batch, -1)
            torch.mm(matrix, layer.in_proj_a.weight.T, out=a)
            torch.mm(matrix, layer.in_proj_b.weight.T, out=beta)
            beta.sigmoid_()
            g.copy_(a).add_(layer.dt_bias)
            torch.ops.aten.softplus.out(g, 1, 20, out=g)
            g.mul_(self.decay)
            conv_qkv[(triton.cdiv(max(layer.key_dim, layer.value_dim), 256), 3, batch)](
                packed,
                layer.conv1d.weight,
                conv,
                q,
                k,
                v,
                layer.key_dim,
                taps,
                *conv.stride(),
                256,
                InputStride=packed.stride(0),
                ValueWidth=layer.value_dim,
            )
            # Match the eager FLA specialization, including repeated key heads and
            # the request cache input dtype. Both affect rounding on later steps.
            for src, dst in ((q, scratch.q_heads), (k, scratch.k_heads)):
                dst.view(batch, keys, heads // keys, kd).copy_(src.unsqueeze(2))
            fused_recurrent_gated_delta_rule_fwd_kernel[
                (triton.cdiv(vd, tile), batch * heads)
            ](
                q=scratch.q_heads,
                k=scratch.k_heads,
                v=v,
                g=g,
                gk=None,
                gv=None,
                beta=beta,
                A_log=None,
                dt_bias=None,
                o=core,
                h0=state,
                ht=scratch.next_state,
                cu_seqlens=None,
                scale=kd**-0.5,
                T=1,
                H=heads,
                HV=heads,
                K=kd,
                V=vd,
                BK=triton.next_power_of_2(kd),
                BV=tile,
                IS_BETA_HEADWISE=True,
                USE_QK_L2NORM_IN_KERNEL=True,
                APPLY_BETA_SIGMOID=False,
                ALLOW_NEG_EIGVAL=False,
                STATE_V_FIRST=False,
                num_warps=1,
                num_stages=3,
            )
            scratch.z.copy_(z.view(batch, heads, vd))
            layer_norm_gated_fwd_kernel[
                lambda meta: (triton.cdiv(batch * heads, meta["BT"]),)
            ](
                x=core,
                g=scratch.z,
                y=gated,
                w=layer.norm.weight,
                b=None,
                residual=None,
                residual_out=None,
                mean=None,
                rstd=scratch.rstd,
                eps=layer.norm.eps,
                T=batch * heads,
                D=vd,
                BD=triton.next_power_of_2(vd),
                NB=triton.cdiv(batch * heads, 65536),
                ACTIVATION=layer.norm.activation,
                IS_RMS_NORM=True,
            )
            layer.out_proj.small_into(gated.view(batch, 1, -1), out)

        inp.zero_()
        conv.zero_()
        state.zero_()
        run()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            run()

    def replay(self, x, live):
        self.scratch.input.copy_(x)
        self.scratch.conv.copy_(live.conv_states)
        self.scratch.state.copy_(live.recurrent_states)
        self.graph.replay()
        live.conv_states.copy_(self.scratch.conv)
        live.recurrent_states.copy_(self.scratch.next_state)
        return self.output


def bind(layer, counters, scratch_sets):
    if not supports(layer):
        raise ValueError("incompatible recurrent graph interface")
    original = layer.forward
    graphs = {}

    def forward(hidden_states, cache_params=None, attention_mask=None, **kwargs):
        x = hidden_states
        batch = x.shape[0]
        if (
            x.ndim == 3
            and x.shape[1] == 1
            and batch in (1, 4)
            and x.dtype == torch.bfloat16
            and x.is_cuda
            and (attention_mask is None or batch == 1 or attention_mask.shape[1] == 1)
            and not kwargs
            and cache_params is not None
            and cache_params.has_previous_state(layer.layer_idx)
        ):
            live = cache_params.layers[layer.layer_idx]
            if (
                live.conv_states.shape
                == (batch, layer.conv_dim, layer.conv_kernel_size)
                and live.conv_states.dtype == x.dtype
                and live.recurrent_states.shape
                == (batch, layer.num_v_heads, layer.head_k_dim, layer.head_v_dim)
                and live.recurrent_states.dtype in (torch.bfloat16, torch.float32)
            ):
                key = (batch, live.recurrent_states.dtype)
                if key not in graphs:
                    geometry = (
                        x.device,
                        x.dtype,
                        batch,
                        x.size(-1),
                        layer.num_k_heads,
                        layer.num_v_heads,
                        layer.head_k_dim,
                        layer.head_v_dim,
                        layer.conv_kernel_size,
                        layer.paired.out_features,
                        live.recurrent_states.dtype,
                    )
                    if geometry not in scratch_sets:
                        scratch_sets[geometry] = Scratch(
                            layer, x, live.recurrent_states.dtype
                        )
                    graphs[key] = FixedStep(layer, scratch_sets[geometry])
                counters["gdn_decode_graph"] += 1
                return graphs[key].replay(x, live)
        return original(
            x, cache_params=cache_params, attention_mask=attention_mask, **kwargs
        )

    layer.forward = forward
