"""Export a local BF16 Llama checkpoint with explicit, stateless operator boundaries."""
import argparse
import copy
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.onnx import symbolic_helper as sym


@torch.library.custom_op("muxrt::rms", mutates_args=())
def rms(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    y = x.float()
    return weight * (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


@torch.library.custom_op("muxrt::rotary", mutates_args=())
def rotary(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    v = x.view(len(x), -1, cos.size(1))
    a, b = v.chunk(2, -1)
    return (v*cos[:, None] + torch.cat((-b, a), -1)*sin[:, None]).reshape_as(x)


@torch.library.custom_op("muxrt::causal_gqa", mutates_args=())
def causal_gqa(q: Tensor, k: Tensor, v: Tensor, width: int) -> Tensor:
    def heads(x):
        return x.view(len(x), -1, width).transpose(0, 1)
    repeat = q.size(1)//k.size(1)
    keys = heads(k).repeat_interleave(repeat, dim=0)
    values = heads(v).repeat_interleave(repeat, dim=0)
    scores = (heads(q) @ keys.transpose(1, 2)) * (width**-0.5)
    scores += torch.full_like(scores, -torch.inf).triu(1)
    out = torch.softmax(scores.float(), dim=-1).to(v.dtype) @ values
    return out.transpose(0, 1).reshape_as(q)


for op in (rms, rotary, causal_gqa):
    op.register_fake(lambda x, *args: torch.empty_like(x))


class Norm(nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.weight = norm.weight
        self.eps = norm.variance_epsilon

    def forward(self, x):
        return rms(x, self.weight, self.eps)


class Attention(nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.attn = attention

    def forward(self, hidden_states, position_embeddings, **kwargs):
        cos, sin = position_embeddings
        a = self.attn
        q = rotary(a.q_proj(hidden_states), cos, sin)
        k = rotary(a.k_proj(hidden_states), cos, sin)
        return a.o_proj(causal_gqa(q, k, a.v_proj(hidden_states), a.head_dim)), None


class Decoder(nn.Module):
    """Reuse the checkpoint's layer and MLP forward methods. No cache or phase code."""

    def __init__(self, model, capacity):
        super().__init__()
        cfg = model.config
        if (cfg.model_type != "llama" or cfg.attention_bias or cfg.mlp_bias or
                cfg.hidden_act != "silu" or not 1 <= capacity <= cfg.max_position_embeddings or
                getattr(cfg, "sliding_window", None) or getattr(cfg, "rope_interleaved", False)):
            raise ValueError("requires a bias-free, full-context Llama with SiLU and split-half RoPE")
        core = model.model
        self.embed = core.embed_tokens
        # Replace child modules only on private layer shells. The caller retains
        # its original forward and the large weight tensors stay shared.
        self.layers = nn.ModuleList(copy.deepcopy(layer, {id(m): m for m in layer.children()})
                                    for layer in core.layers)
        self.norm = Norm(core.norm)
        self.head = model.lm_head
        if getattr(core.rotary_emb, "rope_type", "default") != "default":
            raise ValueError("only fixed default RoPE tables are validated")
        positions = torch.arange(capacity, device=self.embed.weight.device)
        cos, sin = core.rotary_emb(self.embed.weight, positions[None])
        self.register_buffer("cos", cos[0].contiguous())
        self.register_buffer("sin", sin[0].contiguous())
        for layer in self.layers:
            if layer.self_attn.head_dim != cos.size(-1) or layer.self_attn.scaling != cos.size(-1)**-0.5:
                raise ValueError("unsupported rotary dimension or attention scaling")
            layer.input_layernorm = Norm(layer.input_layernorm)
            layer.post_attention_layernorm = Norm(layer.post_attention_layernorm)
            layer.self_attn = Attention(layer.self_attn)

    def forward(self, ids):
        x = self.embed(ids)
        for layer in self.layers:
            x = layer(x, position_embeddings=(self.cos, self.sin))
        return self.head(self.norm(x))


def register_onnx():
    def register(op, fn):
        torch.onnx.register_custom_op_symbolic(op, fn, 17)

    def linear(g, x, w, bias):
        if not sym._is_none(bias):
            raise ValueError("unexpected projection bias")
        return g.op("Gemm", x, w, transB_i=1)

    register("aten::linear", linear)
    register("aten::silu", lambda g, x: g.op("muxrt.graph::SiLU", x).setType(x.type()))
    register("muxrt::rms", lambda g, x, w, eps: g.op(
        "muxrt.graph::RMS", x, w, eps_f=sym._parse_arg(eps, "f")).setType(x.type()))
    register("muxrt::rotary", lambda g, x, c, s: g.op(
        "muxrt.graph::Rotary", x, c, s).setType(x.type()))
    register("muxrt::causal_gqa", lambda g, q, k, v, d: g.op(
        "muxrt.graph::CausalGQA", q, k, v, width_i=sym._parse_arg(d, "i")).setType(q.type()))


@torch.no_grad()
def export(source, dest, capacity):
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(source, local_files_only=True, dtype=torch.bfloat16,
                                                attn_implementation="eager").eval()
    ids = torch.arange(capacity) % model.config.vocab_size
    reference = model(ids[None], use_cache=False).logits[0]
    adapter = Decoder(model, capacity).eval()
    torch.testing.assert_close(adapter(ids), reference, rtol=0, atol=0)
    dest.mkdir(parents=True, exist_ok=True)
    program = torch.export.export(adapter, (ids,))
    torch.testing.assert_close(program.module()(ids), reference, rtol=0, atol=0)
    torch.export.save(program, dest/"decoder.pt2")
    register_onnx()
    torch.onnx.export(adapter, (ids,), dest/"decoder.onnx", dynamo=False, opset_version=17,
                      custom_opsets={"muxrt.graph": 1}, do_constant_folding=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--capacity", type=int, default=32)
    args = parser.parse_args()
    export(args.source, args.dest, args.capacity)
