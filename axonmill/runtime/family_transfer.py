"""Bind portable projection recipes to a validated dense Qwen3.5 text decoder."""

import copy
from types import MethodType

import torch
import triton
from safetensors.torch import load_file
from torch import nn

from ..compilers.folded_gate import tail
from ..family_transfer import PROFILE, checkpoint_plan, projection_plan
from . import fixed_gdn_graph, gdn_prefill, int8_decode, mxfp8, norm
from .adaptive_fp4_input import quantize_nvfp4_triton_kernel
from .folded_gate import FoldedProjection, exact_scale_boost
from .fp8 import FP8Linear, _swiglu_encode
from .prefill_rotary import RotaryPreparation
from .svd_gate import Gate


def packed(lib, weight):
    scale = (weight.abs().amax().float() / 448).clamp_min(1e-12).reshape(1)
    w = (weight.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    op = FP8Linear(w, scale, "gemv")
    op.forward = int8_decode.Projection(lib, op, (w.float() * scale).bfloat16(), 4)
    op.small_into = op.forward.into
    return op


def mlp_forward(self, x):
    # Gate/up is the largest transient at long prefill widths. Each token's
    # MLP is independent, so a fixed pool can bound the expanded buffer.
    rows = x.numel() // x.size(-1)
    if self.transfer_row_limit and rows > self.transfer_row_limit:
        source = x.reshape(rows, x.size(-1))
        out = torch.empty_like(source)
        for start in range(0, rows, self.transfer_row_limit):
            part = source[start : start + self.transfer_row_limit]
            out[start : start + len(part)].copy_(project_mlp(self, part))
        return out.reshape(x.shape)
    return project_mlp(self, x)


def project_mlp(self, x):
    pair = self.gate_up(x)
    width = self.down_proj.in_features
    rows = pair.numel() // (2 * width)
    if rows <= 16:
        gate, up = pair.chunk(2, dim=-1)
        return self.down_proj(self.act_fn(gate) * up)
    encoded = pair.new_empty((triton.cdiv(rows, 16) * 16, width), dtype=torch.uint8)
    _swiglu_encode[(encoded.size(0), triton.cdiv(width, 256))](
        pair, encoded, rows, width, 256
    )
    return self.down_proj.project_encoded(
        encoded.view(self.down_proj.w.dtype), rows, x.shape[:-1], x.dtype
    )


class InputSlice(nn.Module):
    """The two adjacent projections in the family forward share one GEMM per call."""

    def __init__(self, run):
        super().__init__()
        self.forward = run


def bind_pair(layer, pair, widths):
    saved = []

    def qkv(x):
        q, z = pair(x).split(widths, dim=-1)
        saved[:] = [(x, z)]
        return q

    def gate(x):
        original, z = saved.pop()
        if original is not x:
            raise RuntimeError("unexpected QKV/Z input ordering")
        return z

    layer.paired = pair
    layer.in_proj_qkv, layer.in_proj_z = InputSlice(qkv), InputSlice(gate)


def bind_rotary(layer, plan, counters):
    prep = RotaryPreparation(
        layer, {"rotary": plan["rotary"], "bounds": PROFILE["rotary_bounds"]}
    )
    original = layer.forward
    functions = type(layer).forward.__globals__

    def forward(
        hidden_states,
        position_embeddings,
        attention_mask,
        past_key_values=None,
        **kwargs,
    ):
        batch, length = hidden_states.shape[:2]
        if not prep.supports(batch, length, position_embeddings):
            return original(
                hidden_states,
                position_embeddings,
                attention_mask,
                past_key_values,
                **kwargs,
            )
        pair = layer.q_proj(hidden_states)
        q, k, v = prep.eager(
            pair,
            layer.k_proj(hidden_states),
            layer.v_proj(hidden_states),
            position_embeddings,
        )
        gate = pair.view(batch, length, prep.q_heads, 2 * prep.dim)[
            ..., prep.dim :
        ].reshape(batch, length, -1)
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, layer.layer_idx)
        attention = functions["ALL_ATTENTION_FUNCTIONS"].get_interface(
            layer.config._attn_implementation, functions["eager_attention_forward"]
        )
        out, weights = attention(
            layer, q, k, v, attention_mask, dropout=0.0, scaling=layer.scaling, **kwargs
        )
        counters["rotary"] += 1
        return layer.o_proj(
            out.reshape(batch, length, -1).contiguous() * gate.sigmoid()
        ), weights

    layer.forward = forward


def bind_fixed_decode_inputs(layer, counters):
    """Capture the three input projections with all outputs in the admitted async pool."""
    pair, a, b = layer.paired, layer.in_proj_a, layer.in_proj_b
    stock = (pair.forward, a.forward, b.forward)
    graphs = {}
    pending = {}

    def paired(x):
        rows = x.shape[0]
        if x.ndim != 3 or x.shape[1] != 1 or rows not in (1, 4):
            return stock[0](x)
        if rows not in graphs:
            inp = torch.empty_like(x, memory_format=torch.contiguous_format)
            matrix = inp.view(rows, -1)
            out = x.new_empty(rows, 1, pair.out_features)
            ao = x.new_empty(rows, a.out_features)
            bo = torch.empty_like(ao)

            def project():
                pair.small_into(inp, out)
                torch.mm(matrix, a.weight.T, out=ao)
                torch.mm(matrix, b.weight.T, out=bo)

            inp.copy_(x)
            project()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                project()
            graphs[rows] = graph, inp, out, ao.unsqueeze(1), bo.unsqueeze(1)
        graph, inp, out, ao, bo = graphs[rows]
        inp.copy_(x)
        graph.replay()
        pending["a"] = (x, ao)
        pending["b"] = (x, bo)
        counters["gdn_decode_graph"] += 1
        return out

    def take(name, original, x):
        item = pending.pop(name, None)
        return item[1] if item is not None and item[0] is x else original(x)

    pair.forward = paired
    a.forward = lambda x: take("a", stock[1], x)
    b.forward = lambda x: take("b", stock[2], x)


def bind_decode_graph(layer, counters):
    # A graph owns its buffers. Only live request state crosses this boundary.
    orig, graphs = layer.forward, {}

    def forward(hidden_states, cache_params=None, attention_mask=None, **kw):
        x = hidden_states
        if (
            x.shape[1] != 1
            or cache_params is None
            or not cache_params.has_previous_state(layer.layer_idx)
            or kw
            or x.shape[0] not in (1, 4)
        ):
            return orig(
                x, cache_params=cache_params, attention_mask=attention_mask, **kw
            )
        live = cache_params.layers[layer.layer_idx]
        key = (
            x.shape[0],
            None if attention_mask is None else tuple(attention_mask.shape),
        )
        if key not in graphs:
            static = copy.copy(cache_params)
            static.layers = list(cache_params.layers)
            local = copy.copy(live)
            static.layers[layer.layer_idx] = local
            local.conv_states = live.conv_states.clone()
            local.recurrent_states = live.recurrent_states.clone()
            inp = x.clone()
            mask = attention_mask.clone() if attention_mask is not None else None
            orig(inp, cache_params=static, attention_mask=mask)
            graph = torch.cuda.CUDAGraph()
            out = torch.empty_like(inp)
            with torch.cuda.graph(graph):
                out.copy_(orig(inp, cache_params=static, attention_mask=mask))
            graphs[key] = (graph, inp, mask, local, out)
        graph, inp, mask, local, out = graphs[key]
        inp.copy_(x)
        if mask is not None:
            mask.copy_(attention_mask)
        local.conv_states.copy_(live.conv_states)
        local.recurrent_states.copy_(live.recurrent_states)
        graph.replay()
        live.conv_states.copy_(local.conv_states)
        live.recurrent_states.copy_(local.recurrent_states)
        counters["gdn_decode_graph"] += 1
        return out

    layer.forward = forward


def bind(model, checkpoint, factor_root, role, previous):
    if role not in ("rotary", "folded") or torch.cuda.get_device_capability() != (
        12,
        0,
    ):
        raise ValueError("rotary/folded transfer requires the SM120 recipes")
    plan, _ = checkpoint_plan(checkpoint)
    config = model.config
    if (config.model_type, config.get_text_config().model_type) != (
        plan["model_type"],
        plan["text_model_type"],
    ):
        raise ValueError("loaded model_type disagrees with validated checkpoint")
    selected = projection_plan(plan)
    counters = {"rotary": 0, "folded": 0, "svd": 0, "gdn_decode_graph": 0}
    kernels = {}
    lib = int8_decode.library(previous / "libint8_decode.so")
    routes = PROFILE["folded_routes"]
    boosts = {}

    def pair(key, left, right, expected):
        if left.weight.shape != (expected[0], plan["hidden"]) or right.weight.shape != (
            expected[1],
            plan["hidden"],
        ):
            raise ValueError(f"checkpoint projections disagree with config at {key}")
        op = packed(lib, torch.cat((left.weight, right.weight)))
        if key in selected:
            g = Gate(
                load_file(str(factor_root / (key + ".safetensors")), device="cuda")
            )
            if (
                g.codes.shape != (sum(expected), plan["hidden"] // 2)
                or g.down.shape != (plan["hidden"], 32)
                or g.up.shape != (sum(expected), 32)
            ):
                raise ValueError(f"incompatible fitted factors at {key}")
            g.quantize = quantize_nvfp4_triton_kernel
            if role == "folded":
                boost = exact_scale_boost(g.blocks)
                boosts[key] = boost
                factor, hi, a, lo, b = tail(g.up, boost)
                folded = FoldedProjection(
                    g,
                    torch.cat((hi, hi, lo, lo), 1),
                    torch.cat((a, a, b, b), 1),
                    factor,
                    routes,
                    kernels,
                    boost=boost,
                )

                def dispatch(x, out, scratch):
                    result = folded(x, out, scratch)
                    if result is not None:
                        counters["folded"] += 1
                    return result

                g.folded = dispatch
            original = op.forward

            def project(x):
                if x.numel() // x.size(-1) >= g.minimum_rows:
                    counters["svd"] += 1
                    return g(x)
                return original(x)

            op.forward = project
        return op

    layers = model.model.language_model.layers
    if len(layers) != len(plan["layers"]):
        raise ValueError("loaded decoder disagrees with config depth")
    classes = set()
    fixed_blocks = 0
    scratch_sets = {}
    for i, (block, kind) in enumerate(zip(layers, plan["layers"], strict=True)):
        # Convert one source block at a time inside the admitted device pool.
        block.to("cuda")
        mlp = block.mlp
        mlp.gate_up = pair(
            f"mlp-{i}", mlp.gate_proj, mlp.up_proj, [plan["intermediate"]] * 2
        )
        del mlp.gate_proj, mlp.up_proj
        mlp.down_proj = packed(lib, mlp.down_proj.weight)
        mlp.transfer_row_limit = (
            1024 if torch.cuda.get_allocator_backend() == "cudaMallocAsync" else 0
        )
        mlp.forward = MethodType(mlp_forward, mlp)
        if kind == "linear_attention":
            gdn = block.linear_attn
            sizes = [plan["gdn_qkv"], plan["gdn_z"]]
            op = pair(f"gdn-{i}", gdn.in_proj_qkv, gdn.in_proj_z, sizes)
            bind_pair(gdn, op, sizes)
            gdn.out_proj = packed(lib, gdn.out_proj.weight)
            classes.add(type(gdn).__name__)
            if torch.cuda.get_allocator_backend() == "cudaMallocAsync":
                if fixed_gdn_graph.supports(gdn):
                    fixed_gdn_graph.bind(gdn, counters, scratch_sets)
                    fixed_blocks += 1
                else:
                    bind_fixed_decode_inputs(gdn, counters)
            else:
                bind_decode_graph(gdn, counters)
        else:
            attn = block.self_attn
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(attn, name, packed(lib, getattr(attn, name).weight))
            bind_rotary(attn, plan, counters)
    model.to("cuda")
    head = model.get_output_embeddings()
    head.forward = int8_decode.Projection(lib, head, head.weight, 4)
    if classes and plan["gdn_key_dim"] == plan["gdn_value_dim"] == 128:
        gdn_prefill.bind(
            model, previous, {"classes": classes, "expanded_query_heads": True}
        )
    norm.bind(model, previous, {"fuse_reduction": True})
    mxfp8.bind(
        model,
        previous,
        {"maximum_rows": 32768, "minimum_rows": 512, "direct_minimum_rows": 192},
    )
    scope = "per GDN decode block"
    if torch.cuda.get_allocator_backend() == "cudaMallocAsync":
        if fixed_blocks == 0:
            scope = "GDN decode input projections"
        elif fixed_blocks == plan["layers"].count("linear_attention"):
            scope = "per GDN decode block (fixed pool)"
        else:
            scope = "mixed GDN block and input projection graphs"
    return {
        "plan": plan,
        "projections": list(selected),
        "calls": counters,
        "fixed_block_graph_layers": fixed_blocks,
        "graph_scope": scope,
        "scale_boosts": boosts,
    }
