"""Time numerically matched DeltaNet convolution and SwiGLU tiles on frozen prefill sizes."""

import argparse
import json
from pathlib import Path

import torch
import triton

from axonmill.runtime.fp8 import _swiglu_encode
from axonmill.runtime.gdn_conv_layout import _prefill
from .prefill_products import milliseconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    config = config.get("text_config", config)
    rng = torch.Generator(device="cuda").manual_seed(321)
    def random(shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rng)
    channels = config["linear_num_key_heads"] * config["linear_key_head_dim"]
    taps = config["linear_conv_kernel_dim"]
    width = config["intermediate_size"]
    measurements = {}
    for batch, length in ((1, 320), (4, 302), (1, 1024), (4, 1024)):
        rows = batch * length
        x = random((batch, length, channels * 3)).transpose(1, 2)
        w = random((3 * channels, 1, taps))
        out = x.new_empty((3, batch, length, channels))
        def convolve(t, c, warps):
            _prefill[(triton.cdiv(length, t), triton.cdiv(channels, c), batch * 3)](
                x, w, out, length, batch, channels, *x.stride(), taps, t, c, num_warps=warps)
        convolve(16, 64, 4)
        expected = out.clone()
        conv = []
        for t, c in ((16,64), (4,128), (4,256), (8,128), (8,256), (16,128), (16,256),
                     (32,64), (32,128), (32,256), (64,64)):
            for warps in (4, 8):
                convolve(t, c, warps)
                if not torch.equal(out, expected):
                    raise ValueError(f"changed convolution at {batch}x{length}, {(t,c,warps)}")
                conv.append(dict(tile=[t,c,warps], ms=milliseconds(lambda: convolve(t,c,warps))))
        pair = random((rows, 2 * width))
        dest = torch.empty(rows, width, device="cuda", dtype=torch.uint8)
        def activate(block, warps):
            _swiglu_encode[(rows, triton.cdiv(width, block))](
                pair, dest, rows, width, block, num_warps=warps)
        activate(256, 4)
        expected = dest.clone()
        activation = []
        for block in (128,256,512,1024,2048):
            for warps in (4,8):
                activate(block, warps)
                if not torch.equal(dest, expected):
                    raise ValueError(f"changed activation codes at {batch}x{length}, {(block,warps)}")
                activation.append(dict(tile=[block,warps], ms=milliseconds(lambda: activate(block,warps))))
        measurements[f"{batch}x{length}"] = dict(conv=conv, swiglu=activation)
        print(batch, length, min(conv,key=lambda v:v["ms"]), min(activation,key=lambda v:v["ms"]),flush=True)
    args.output.write_text(json.dumps(dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
            seed=321, config=dict(channels=channels,taps=taps,width=width), cases=measurements), indent=2)+"\n")


if __name__ == "__main__":
    main()
