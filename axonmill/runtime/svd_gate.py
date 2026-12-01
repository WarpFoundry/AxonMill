"""Run a fitted NVFP4 gate/up projection with a fused BF16 low-rank correction."""

from importlib.metadata import version

import torch
import triton
from flashinfer.gemm.gemm_svdquant import mm_nvfp4_svdquant
from safetensors.torch import load_file
from torchao.prototype.mx_formats.kernels import quantize_nvfp4_triton_kernel


class Gate:
    def __init__(self, tensors):
        self.codes = tensors["codes"]
        self.blocks = tensors["blocks"].view(torch.uint8).flatten()
        self.scale, self.alpha = tensors["scale"], tensors["alpha"]
        self.down, self.up = tensors["down"], tensors["up"]
        self.minimum_rows = 64

    def __call__(self, x, out=None, scratch=None):
        k = x.size(-1)
        rows = x.reshape(-1, k)
        m = rows.size(0)
        n, rank = self.up.shape

        def buffer(name, shape, dtype):
            key = ("svd_gate", name, tuple(shape), dtype)
            if scratch is None:
                return x.new_empty(shape, dtype=dtype)
            if key not in scratch:
                scratch[key] = x.new_empty(shape, dtype=dtype)
            return scratch[key]

        a = buffer("codes", (m, k // 2), torch.uint8)
        sf = buffer("scales", (triton.cdiv(m, 128) * 128, triton.cdiv(k, 64) * 4), torch.float8_e4m3fn)
        correction = buffer("correction", (m, rank), torch.bfloat16)
        if out is None:
            out = x.new_empty((m, n))
        target = out.view(m, n)
        quantize_nvfp4_triton_kernel[(triton.cdiv(k, 64), triton.cdiv(m, 128))](
            rows, self.scale, a, sf, *rows.stride(), m, k, USE_TENSOR_SCALE=True,
            MASK_SCALES=(m % 128 != 0 or k % 64 != 0))
        torch.mm(rows, self.down, out=correction)
        mm_nvfp4_svdquant(a, self.codes, sf.view(torch.uint8).flatten(), self.blocks, self.alpha,
                          correction, self.up, out=target, backend="cute-dsl")
        return target.view(*x.shape[:-1], n)


def bind(model, root, stage):
    if torch.cuda.get_device_capability() != (12, 0) or any(version(k) != v for k, v in stage["versions"].items()):
        raise ValueError("SVD gate requires the calibrated SM120 kernel environment")
    data = load_file(str(root / "svd_gate.safetensors"), device="cuda")
    for name in stage["names"]:
        layer = model.get_submodule(name)
        gate = Gate({key: data[f"{name}.{key}"] for key in ("codes", "blocks", "scale", "alpha", "down", "up")})
        if (not hasattr(layer, "native_into") or layer.w.shape != (gate.up.size(0), gate.down.size(0))
                or gate.codes.shape != (gate.up.size(0), gate.down.size(0) // 2)):
            raise ValueError(f"incompatible calibrated gate/up projection at {name}")
        def forward(x, original=layer.forward, gate=gate):
            if x.dtype == torch.bfloat16 and x.numel() // x.size(-1) >= gate.minimum_rows:
                return gate(x)
            return original(x)
        layer.forward = forward
        layer.svd_prefill = gate
    return dict(operator="nvfp4-svd-gate", rank=stage["rank"], layers=len(stage["names"]))
