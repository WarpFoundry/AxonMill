"""Independent one-layer EAGLE3 draft head for SpecForge-format Llama weights."""

from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaAttention, LlamaMLP, LlamaRMSNorm, LlamaRotaryEmbedding


class Head(nn.Module):
    def __init__(self, cfg, target_width):
        super().__init__()
        self.config = cfg
        h = cfg.hidden_size
        self.fc = nn.Linear(3 * target_width, h, bias=False)
        self.midlayer = block = nn.Module()
        block.self_attn = LlamaAttention(cfg, 0)
        for name in ("q_proj", "k_proj", "v_proj"):
            size = getattr(block.self_attn, name).out_features
            setattr(block.self_attn, name, nn.Linear(2 * h, size, bias=False))
        block.mlp = LlamaMLP(cfg)
        block.input_layernorm = LlamaRMSNorm(h, cfg.rms_norm_eps)
        block.post_attention_layernorm = LlamaRMSNorm(h, cfg.rms_norm_eps)
        block.hidden_norm = LlamaRMSNorm(h, cfg.rms_norm_eps)
        self.norm = LlamaRMSNorm(h, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(h, cfg.draft_vocab_size, bias=False)

    @classmethod
    def from_checkpoint(cls, path, target):
        path = Path(path)
        cfg = LlamaConfig.from_pretrained(path, local_files_only=True)
        if (cfg.architectures[0] not in {"Eagle3LlamaForCausalLM", "LlamaForCausalLMEagle3"}
                or cfg.num_hidden_layers != 1 or cfg.hidden_size != target.config.hidden_size
                or cfg.vocab_size != target.config.vocab_size):
            raise ValueError("unsupported EAGLE3 head or incompatible target")
        cfg._attn_implementation = "sdpa"
        with torch.device("meta"):
            head = cls(cfg, target.config.hidden_size)
        dev = target.get_input_embeddings().weight.device
        weights = load_file(str(path / "model.safetensors"), device=str(dev))
        offsets = weights.pop("d2t").long()
        allowed = weights.pop("t2d")
        mapping = torch.arange(cfg.draft_vocab_size, device=dev) + offsets
        if (mapping.shape != (cfg.draft_vocab_size,) or len(allowed) != cfg.vocab_size
                or int(mapping.min()) < 0 or int(mapping.max()) >= cfg.vocab_size
                or not torch.equal(allowed.nonzero().flatten(), mapping)):
            raise ValueError("invalid EAGLE3 vocabulary mapping")
        head.load_state_dict(weights, assign=True)
        head.register_buffer("token_map", mapping, persistent=False)
        head.rotary = LlamaRotaryEmbedding(config=cfg, device=dev)
        return head.eval()

    def fuse(self, body, features, shifted):
        # Verification supplies three target features. Recursive draft steps supply one.
        hidden = self.fc(features) if features.size(-1) != self.config.hidden_size else features
        embeds = self.midlayer.input_layernorm(body.embed_tokens(shifted))
        inputs = torch.cat((embeds, self.midlayer.hidden_norm(hidden)), dim=-1)
        return hidden, inputs

    def block(self, body, fused, cache, positions, mask):
        hidden, inputs = fused
        layer = self.midlayer
        attended, _ = layer.self_attn(inputs, attention_mask=mask, past_key_values=cache,
                                      position_embeddings=self.rotary(hidden, positions))
        residual = hidden + attended
        output = residual + layer.mlp(layer.post_attention_layernorm(residual))
        return output[:, -1:]

    def scores(self, hidden):
        return self.lm_head(self.norm(hidden))

    def prime(self, body, features, shifted, cache):
        n = shifted.shape[1]
        start = cache.get_seq_length()
        positions = torch.arange(start, start + n, device=shifted.device)
        past = torch.arange(start + n, device=shifted.device)
        mask = features.new_zeros((1, 1, n, start + n))
        mask.masked_fill_(past[None] > positions[:, None], torch.finfo(features.dtype).min)
        return self.block(body, self.fuse(body, features, shifted), cache, positions[None], mask)
