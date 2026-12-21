"""Export a captured BF16 causal checkpoint with explicit, stateless operator boundaries."""
import argparse
from pathlib import Path

import torch
from torch import nn

if __package__:
    from .forward_graph import lower
    from .standard_onnx import Writer
    from .decoder_attention import causal_gqa, rotary
    from .decoder_graph import rms, group_rms
else:
    from forward_graph import lower
    from standard_onnx import Writer
    from decoder_attention import causal_gqa, rotary
    from decoder_graph import rms, group_rms


class Forward(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.checkpoint = model

    def forward(self, ids):
        return self.checkpoint(ids[None], use_cache=False).logits[0]


@torch.no_grad()
def Decoder(model, capacity):
    """Capture the original forward without changing the checkpoint modules."""
    if not 1 <= capacity <= model.config.max_position_embeddings:
        raise ValueError("invalid capture capacity")
    if model.training:
        raise ValueError("capture requires an evaluation model")
    if any(getattr(m, "rope_type", "default") != "default" for m in model.modules()):
        raise ValueError("only fixed default RoPE tables are validated")
    ids = torch.arange(capacity, device=next(model.parameters()).device) % model.config.vocab_size
    return lower(torch.export.export(Forward(model), (ids,)))


@torch.no_grad()
def export(source, dest, capacity, *, attention="eager", external=None, onnx_only=False):
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(source, local_files_only=True, dtype=torch.bfloat16,
                                                attn_implementation=attention).eval()
    export_forward(model, dest, capacity, external=external, onnx_only=onnx_only)


@torch.no_grad()
def export_forward(model, dest, capacity, *, external=None, onnx_only=False):
    """Export an evaluated local module with a causal-LM forward and no cache."""
    adapter = Decoder(model, capacity).eval()
    ids = torch.arange(capacity, device=next(model.parameters()).device) % model.config.vocab_size
    reference = model(ids[None], use_cache=False).logits[0]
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
    parser.add_argument("--attention", choices=("eager", "sdpa"), default="eager")
    args = parser.parse_args()
    export(args.source, args.dest, args.capacity, attention=args.attention,
           external=args.external_data, onnx_only=args.onnx_only)
