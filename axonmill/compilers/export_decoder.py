"""Export a local BF16 Llama or Qwen3 checkpoint with explicit, stateless operator boundaries."""
import argparse
import copy
from pathlib import Path

import torch
from torch import nn

if __package__:
    from .standard_onnx import Writer
    from .decoder_attention import causal_gqa, rotary
    from .decoder_graph import rms, group_rms
else:
    from standard_onnx import Writer
    from decoder_attention import causal_gqa, rotary
    from decoder_graph import rms, group_rms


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
        self.grouped = hasattr(attention, "q_norm")
        if self.grouped != hasattr(attention, "k_norm"):
            raise ValueError("expected both query and key normalization")
        if self.grouped and any(norm.weight.shape != (attention.head_dim,)
                                for norm in (attention.q_norm, attention.k_norm)):
            raise ValueError("expected one scale per head feature")

    def forward(self, hidden_states, position_embeddings, **kwargs):
        cos, sin = position_embeddings
        a = self.attn
        if self.grouped:
            q, k = a.q_proj(hidden_states), a.k_proj(hidden_states)
            q = group_rms(q, a.q_norm.weight, a.q_norm.variance_epsilon)
            k = group_rms(k, a.k_norm.weight, a.k_norm.variance_epsilon)
            q, k = rotary(q, cos, sin), rotary(k, cos, sin)
        else:
            q = rotary(a.q_proj(hidden_states), cos, sin)
            k = rotary(a.k_proj(hidden_states), cos, sin)
        return a.o_proj(causal_gqa(q, k, a.v_proj(hidden_states), a.head_dim)), None


class Decoder(nn.Module):
    """Reuse the checkpoint's layer and MLP forward methods. No cache or phase code."""

    def __init__(self, model, capacity):
        super().__init__()
        cfg = model.config
        if (cfg.model_type not in ("llama", "qwen3") or cfg.attention_bias or getattr(cfg, "mlp_bias", False) or
                cfg.hidden_act != "silu" or not 1 <= capacity <= cfg.max_position_embeddings or
                getattr(cfg, "sliding_window", None) or getattr(cfg, "rope_interleaved", False)):
            raise ValueError("requires a bias-free, full-context Llama or Qwen3 with SiLU and split-half RoPE")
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


@torch.no_grad()
def export(source, dest, capacity, *, external=None, onnx_only=False):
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
    if not onnx_only:
        torch.export.save(program, dest/"decoder.pt2")
    Writer(program).save(dest/"decoder.onnx", external=external)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--capacity", type=int, default=32)
    parser.add_argument("--external-data", action=argparse.BooleanOptionalAction, default=None,
                        help="store ONNX weights separately (default: automatic from 1 GiB)")
    parser.add_argument("--onnx-only", action="store_true",
                        help="validate the captured program in memory and omit the .pt2 copy")
    args = parser.parse_args()
    export(args.source, args.dest, args.capacity, external=args.external_data, onnx_only=args.onnx_only)
