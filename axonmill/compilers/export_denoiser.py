"""Export a static Diffusers UNet2DModel with explicit noisy sample and time code inputs."""
import argparse
from pathlib import Path

import torch
from torch import nn, Tensor
from torch.nn import functional as F
from torch.onnx import symbolic_helper as sym


@torch.library.custom_op("denoise::attention", mutates_args=())
def attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    def heads(x):
        return x.flatten(2).transpose(1, 2).unsqueeze(1)
    out = F.scaled_dot_product_attention(heads(q), heads(k), heads(v))
    return out.squeeze(1).transpose(1, 2).reshape_as(q).contiguous()


attention.register_fake(lambda q, k, v: torch.empty_like(q))


class SpatialAttention(nn.Module):
    def __init__(self, layer):
        super().__init__()
        if (layer.heads != 1 or layer.scale != 1/16 or not layer.residual_connection
                or layer.rescale_output_factor != 1 or layer.is_cross_attention
                or layer.spatial_norm is not None or layer.norm_q is not None or layer.norm_k is not None):
            raise ValueError("expected single-head residual spatial attention")
        self.group_norm = layer.group_norm
        for key, linear in zip(("query", "key", "value", "proj_attn"),
                               (layer.to_q, layer.to_k, layer.to_v, layer.to_out[0]), strict=True):
            if linear.weight.shape != (256, 256) or linear.bias is None:
                raise ValueError("expected square spatial projections")
            setattr(self, key, linear)

    def forward(self, x, temb=None):
        def project(layer, data):
            return F.conv2d(data, layer.weight.unsqueeze(2).unsqueeze(3), layer.bias)
        y = self.group_norm(x)
        y = attention(project(self.query, y), project(self.key, y), project(self.value, y))
        return x + project(self.proj_attn, y)


class Denoiser(nn.Module):
    def __init__(self, model):
        super().__init__()
        from diffusers.models.attention_processor import Attention
        for name, layer in list(model.named_modules()):
            if isinstance(layer, Attention):
                model.set_submodule(name, SpatialAttention(layer))
        model.time_proj = nn.Identity()
        self.model = model

    def forward(self, sample, code):
        return self.model(sample, code, return_dict=False)[0]


@torch.no_grad()
def export(checkpoint, output):
    from diffusers import UNet2DModel
    model = UNet2DModel.from_pretrained(checkpoint, local_files_only=True, use_safetensors=True,
                                        low_cpu_mem_usage=False).eval()
    if (model.config.sample_size != 32 or model.config.time_embedding_type != "positional"
            or model.config.freq_shift != 1 or model.config.flip_sin_to_cos):
        raise ValueError("unsupported time embedding or sample size")
    torch.manual_seed(7)
    probes = []
    for step in (0, 123, 999):
        x = torch.randn(1, 3, 32, 32)
        t = torch.tensor([step])
        probes.append((x, model.time_proj(t), model(x, t).sample))
    adapter = Denoiser(model).eval()
    inputs = probes[0][:2]
    p = torch.export.export(adapter, inputs, strict=False)
    output.mkdir(exist_ok=True, parents=True)
    torch.export.save(p, output/"denoiser.pt2")
    run = torch.export.load(output/"denoiser.pt2").module()
    for x, code, expected in probes:
        actual = run(x, code)
        print("max error", (actual-expected).abs().max().item())
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

    def group_norm(g, x, groups, scale, bias, eps, cudnn):
        return g.op("muxrt.denoise::GroupNorm", x, scale, bias,
                    groups_i=sym._parse_arg(groups, "i"), eps_f=sym._parse_arg(eps, "f")).setType(x.type())

    def pad(g, x, padding, mode, value):
        if (sym._parse_arg(padding, "is") != [0, 1, 0, 1] or sym._parse_arg(mode, "s") != "constant"
                or sym._parse_arg(value, "f") != 0):
            raise ValueError("expected right/bottom zero padding")
        pads = g.op("Constant", value_t=torch.tensor([0, 0, 0, 0, 0, 0, 1, 1]))
        return g.op("Pad", x, pads)

    symbolics = [
        ("aten::pad", pad),
        ("aten::group_norm", group_norm),
        ("aten::silu", lambda g, x: g.op("muxrt.denoise::SiLU", x).setType(x.type())),
        ("denoise::attention", lambda g, q, k, v: g.op("muxrt.denoise::Attention", q, k, v).setType(q.type())),
    ]
    import onnx
    try:
        for name, fn in symbolics:
            torch.onnx.register_custom_op_symbolic(name, fn, 17)
        torch.onnx.export(adapter, inputs, output/"denoiser.onnx", opset_version=17, dynamo=False,
                          input_names=["sample", "code"], output_names=["noise"],
                          custom_opsets={"muxrt.denoise": 1}, do_constant_folding=False)
        onnx.checker.check_model(str(output/"denoiser.onnx"))
    finally:
        for name, _ in symbolics:
            torch.onnx.unregister_custom_op_symbolic(name, 17)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.output)
