"""Explicit BF16 decoder export. State transitions are typed operator boundaries."""
from pathlib import Path
import argparse

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@torch.library.custom_op("axonmill::unit_rms", mutates_args=())
def unit_rms(x: Tensor, scale: Tensor, eps: float) -> Tensor:
    y = x.float()
    y = y * (y.square().mean(-1, keepdim=True) + eps).rsqrt()
    return (y * (scale.float() + 1)).to(x.dtype)


@unit_rms.register_fake
def _unit_shape(x, scale, eps):
    return torch.empty_like(x)


def reference_scan(q: Tensor, k: Tensor, v: Tensor, decay: Tensor, beta: Tensor) -> Tensor:
    """Causal delta recurrence with a zero initial state, in [batch, time, head, channel] order.

    The block size and FP32 boundaries are part of the offline numerical
    reference. Keep the block solve independent of installed model libraries.
    """
    tile = 64
    length = q.size(1)
    if length == 0:
        raise ValueError("expected a nonempty sequence")
    pad = (-length) % tile

    def blocks(x):
        rows = x.transpose(1, 2).contiguous().float()
        return F.pad(rows, (0, 0, 0, pad)).unflatten(2, (-1, tile))

    def unit(x):
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)

    queries = unit(blocks(q)) * (q.size(-1) ** -0.5)
    keys, values = unit(blocks(k)), blocks(v)
    rate = blocks(beta.unsqueeze(-1))
    log_prefix = blocks(decay.unsqueeze(-1)).squeeze(-1).cumsum(-1)
    prefix = log_prefix.exp().unsqueeze(-1)
    distance = log_prefix.unsqueeze(-1) - log_prefix.unsqueeze(-2)
    future = torch.ones((tile, tile), device=q.device, dtype=torch.bool).triu(1)
    causal = distance.masked_fill(future, -torch.inf).exp()

    # Each row corrects the prediction made by all earlier writes. Solve
    # once for the value term and once for the incoming state's coefficient.
    write = rate * keys
    system = (write @ keys.mT) * causal
    target = torch.linalg.solve_triangular(system, rate * values, upper=False, unitriangular=True)
    read = torch.linalg.solve_triangular(system, write * prefix, upper=False, unitriangular=True)
    weights = (queries @ keys.mT) * causal
    last = log_prefix[..., -1:]
    carry = keys * (last - log_prefix).exp().unsqueeze(-1)
    initial = queries * prefix
    state = keys.new_zeros((*keys.shape[:2], keys.size(-1), values.size(-1)))
    result = []
    for i in range(keys.size(2)):
        change = target[:, :, i] - read[:, :, i] @ state
        result.append(initial[:, :, i] @ state + weights[:, :, i] @ change)
        state = last[:, :, i].exp().unsqueeze(-1) * state + carry[:, :, i].mT @ change
    return torch.cat(result, dim=2)[:, :, :length].transpose(1, 2).to(v.dtype).contiguous()


@torch.library.custom_op("axonmill::delta_filter", mutates_args=())
def delta_filter(qkv: Tensor, z: Tensor, a: Tensor, b: Tensor, kernel: Tensor,
                 bias: Tensor, rate: Tensor, scale: Tensor, key: int, eps: float) -> Tensor:
    rows, heads = a.shape
    conv = F.conv1d(qkv.T[None], kernel, padding=kernel.size(-1)-1, groups=qkv.size(1))
    packed = F.silu(conv[..., :rows]).transpose(1, 2)
    key_heads, remainder = divmod(qkv.size(1) - z.size(1), 2 * key)
    if key_heads <= 0 or remainder or heads % key_heads:
        raise ValueError("invalid grouped delta projection")
    q, k, v = packed.split((key_heads * key, key_heads * key, z.size(1)), -1)
    q, k = (x.reshape(1, rows, key_heads, key) for x in (q, k))
    if heads != key_heads:
        q, k = (x.repeat_interleave(heads // key_heads, dim=2) for x in (q, k))
    v = v.reshape(1, rows, heads, -1)
    log_decay = -rate.float().exp() * F.softplus(a.float() + bias)
    out = reference_scan(q, k, v, log_decay[None], b.sigmoid()[None])
    x = out.float()
    x = (x * (x.square().mean(-1, keepdim=True) + eps).rsqrt()).to(qkv.dtype)
    return ((scale * x).reshape_as(z) * F.silu(z.float())).to(z.dtype)


@delta_filter.register_fake
def _delta_shape(qkv, z, a, b, kernel, bias, rate, scale, key, eps):
    return torch.empty_like(z)


def rotary_factors(pos: Tensor, span: int, theta: float, dtype: torch.dtype):
    """Use the same frequency and rounding boundaries in export and replay."""
    inv = 1 / (theta ** (torch.arange(0, span, 2, device=pos.device).float() / span))
    phase = torch.outer(pos, inv)[:, None]
    return phase.cos().to(dtype), phase.sin().to(dtype)


@torch.library.custom_op("axonmill::gated_gqa", mutates_args=())
def gated_gqa(query: Tensor, key: Tensor, value: Tensor, qn: Tensor, kn: Tensor,
              span: int, theta: float, eps: float) -> Tensor:
    rows, width = query.size(0), qn.numel()
    q, gate = query.view(rows, -1, 2*width).chunk(2, -1)
    pos = torch.arange(rows, device=q.device, dtype=torch.float32)
    c, s = rotary_factors(pos, span, theta, q.dtype)

    def rotate(x, w):
        x = unit_rms(x.reshape(rows, -1, width), w, eps)
        u, v = x[..., :span].chunk(2, -1)
        return torch.cat((u*c-v*s, v*c+u*s, x[..., span:]), -1).transpose(0, 1)

    q, k = rotate(q, qn), rotate(key, kn)
    repeat = q.size(0) // k.size(0)
    v = value.view(rows, -1, width).transpose(0, 1)
    scores = (q @ k.repeat_interleave(repeat, 0).transpose(-2, -1)) * width**-0.5
    scores.masked_fill_(pos[None, :] > pos[:, None], torch.finfo(q.dtype).min)
    y = scores.softmax(-1, dtype=torch.float32).to(q.dtype) @ v.repeat_interleave(repeat, 0)
    return (y.transpose(0, 1) * gate.sigmoid()).reshape(rows, -1)


@gated_gqa.register_fake
def _gqa_shape(query, key, value, qn, kn, span, theta, eps):
    return query.new_empty((query.size(0), query.size(1)//2))


class Hybrid(nn.Module):
    def __init__(self, source):
        super().__init__()
        c = source.config
        if (not c.tie_word_embeddings or not c.attn_output_gate or c.attention_bias
                or c.hidden_act != "silu" or c.linear_num_key_heads <= 0
                or c.linear_num_value_heads <= 0 or c.linear_num_value_heads % c.linear_num_key_heads
                or c.rope_parameters["rope_type"] != "default"
                or source.lm_head.weight is not source.model.embed_tokens.weight):
            raise ValueError("unsupported decoder layout")
        self.body = source.model
        self.eps = float(c.rms_norm_eps)
        self.theta = float(c.rope_parameters["rope_theta"])
        span = c.head_dim * c.rope_parameters["partial_rotary_factor"]
        if not (2 <= span <= c.head_dim and span % 2 == 0):
            raise ValueError("invalid rotary span")
        self.span = int(span)
        self.key = c.linear_key_head_dim

    def forward(self, ids):
        x = self.body.embed_tokens(ids)
        for layer in self.body.layers:
            h = unit_rms(x, layer.input_layernorm.weight, self.eps)
            if hasattr(layer, "linear_attn"):
                m = layer.linear_attn
                delta = delta_filter(m.in_proj_qkv(h), m.in_proj_z(h), m.in_proj_a(h),
                                     m.in_proj_b(h), m.conv1d.weight, m.dt_bias, m.A_log,
                                     m.norm.weight, self.key, self.eps)
                x = x + m.out_proj(delta)
            else:
                m = layer.self_attn
                attn = gated_gqa(m.q_proj(h), m.k_proj(h), m.v_proj(h), m.q_norm.weight,
                                 m.k_norm.weight, self.span, self.theta, self.eps)
                x = x + m.o_proj(attn)
            h = unit_rms(x, layer.post_attention_layernorm.weight, self.eps)
            x = x + layer.mlp(h)
        return F.linear(unit_rms(x, self.body.norm.weight, self.eps), self.body.embed_tokens.weight)


@torch.no_grad()
def load_source(source):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(source, local_files_only=True,
                                                dtype=torch.bfloat16, attn_implementation="eager").eval()
    # Preserve storage precision for the small recurrence tensors even when
    # the upstream loader applies a uniform dtype to the language module.
    from safetensors import safe_open
    pending = dict(model.model.named_parameters())
    for path in sorted(source.glob("*.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as shard:
            for name in shard.keys():
                if not name.startswith("model.language_model."):
                    continue
                target = pending.pop(name.removeprefix("model.language_model."))
                data = shard.get_tensor(name)
                if data.shape != target.shape or data.dtype not in (torch.bfloat16, torch.float32):
                    raise ValueError(f"unsupported parameter {name}")
                target.data = data
    if pending:
        raise ValueError(f"missing parameters {sorted(pending)}")
    return model


@torch.no_grad()
def capture(source, capacity):
    model = load_source(source)
    if not 1 <= capacity <= min(model.config.max_position_embeddings, 8192):
        raise ValueError("invalid capacity")
    adapter = Hybrid(model).eval()
    if capacity == 1:
        return torch.export.export(adapter, (torch.arange(1),))
    rows = torch.export.Dim("tokens", min=1, max=capacity)
    return torch.export.export(adapter, (torch.arange(min(16, capacity)),), dynamic_shapes=({0: rows},))


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--capacity", type=int, default=1024)
    args = parser.parse_args(argv)
    args.output.mkdir()
    ep = capture(args.source, args.capacity)
    torch.export.save(ep, args.output / "decoder.pt2")
    from .hybrid_plan import write_onnx
    write_onnx(ep, args.output / "decoder.onnx")


if __name__ == "__main__":
    main()
