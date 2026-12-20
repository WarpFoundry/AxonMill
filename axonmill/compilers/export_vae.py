"""Capture the FP16 spatial decoder of a local SD 1.5 VAE."""
import argparse
from pathlib import Path

import torch
from torch import nn

from .spatial import SpatialAttention
from .standard_onnx import Writer


class Decoder(nn.Module):
    def __init__(self, vae):
        super().__init__()
        self.post_quant_conv = vae.post_quant_conv
        self.decoder = vae.decoder

    def forward(self, latent):
        return self.decoder(self.post_quant_conv(latent))


@torch.no_grad()
def export(checkpoint, output):
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(checkpoint/"vae", local_files_only=True, variant="fp16",
                                       use_safetensors=True, torch_dtype=torch.float16)
    model = Decoder(vae).eval().cuda()
    sample = torch.randn((1, 4, 64, 64), generator=torch.Generator().manual_seed(193), dtype=torch.float16)
    ref = model(sample.cuda())
    layers = model.decoder.mid_block.attentions
    if len(layers) != 1:
        raise ValueError("expected a single VAE attention layer")
    layers[0] = SpatialAttention(layers[0], 512).eval()
    program = torch.export.export(model.cpu(), (sample,), strict=False)
    output.mkdir(parents=True, exist_ok=True)
    torch.export.save(program, output/"vae.pt2")
    actual = torch.export.load(output/"vae.pt2").module().cuda()(sample.cuda())
    error = (actual.float()-ref.float()).abs()
    print("FP16 adapter MAE", error.mean().item(), "max", error.max().item(), flush=True)
    torch.testing.assert_close(actual, ref, rtol=0, atol=0.01)
    Writer(program).save(output/"vae.onnx", external=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.output)
