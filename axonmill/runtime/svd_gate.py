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
        self.quantize = quantize_nvfp4_triton_kernel
        self.minimum_rows = 64
        self.routes = {}
        self.hardware_pack = None
        self.folded = None

    def __call__(self, x, out=None, scratch=None):
        if self.folded is not None:
            value = self.folded(x, out, scratch)
            if value is not None:
                return value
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
        route = self.routes.get(m)
        if route and route[0] and rows.is_contiguous():
            from .fp4_input_kernel import prepare
            prepare(rows, self.down, self.scale, a, sf.view(torch.uint8), correction, route[0])
        else:
            if self.hardware_pack is None or not self.hardware_pack(rows, a, sf):
                self.quantize[(triton.cdiv(k, 64), triton.cdiv(m, 128))](
                    rows, self.scale, a, sf, *rows.stride(), m, k, USE_TENSOR_SCALE=True,
                    MASK_SCALES=(m % 128 != 0 or k % 64 != 0))
            torch.mm(rows, self.down, out=correction)
        blocks = sf.view(torch.uint8).flatten()
        if route and route[1] is not None:
            args = [a, self.codes, blocks, self.blocks, self.alpha, correction, self.up, None, target]
            route[1](inputs=args, tactic=route[2])
        else:
            mm_nvfp4_svdquant(a, self.codes, blocks, self.blocks, self.alpha,
                              correction, self.up, out=target, backend="cute-dsl")
        return target.view(*x.shape[:-1], n)


def bind(model, root, stage):
    if torch.cuda.get_device_capability() != (12, 0) or any(version(k) != v for k, v in stage["versions"].items()):
        raise ValueError("SVD gate requires the calibrated SM120 kernel environment")
    recurrent = stage.get("projection") == "gdn-input-pair"
    filename = "svd_gdn_pair.safetensors" if recurrent else "svd_gate.safetensors"
    data = load_file(root / filename, device="cuda")
    prepared = set()
    routes_by_shape = {}
    for name in stage["names"]:
        layer = model.get_submodule(name)
        gate = Gate({key: data[f"{name}.{key}"] for key in ("codes", "blocks", "scale", "alpha", "down", "up")})
        if stage.get("activation_scaling") == "minimum-block-mse":
            from .adaptive_fp4_input import quantize_nvfp4_triton_kernel as adaptive_quantize
            gate.quantize = adaptive_quantize
        if stage.get("sm120_routes"):
            from .fp4_input_kernel import configure
            geometry = (*gate.up.shape, gate.down.size(0))
            if geometry not in routes_by_shape:
                configure(gate, stage["sm120_routes"])
                routes_by_shape[geometry] = gate.routes
            else:
                gate.routes = routes_by_shape[geometry]
        if recurrent:
            if not hasattr(layer, "prefill_input_pair") or not hasattr(layer, "normalized_qkv_prefill"):
                raise ValueError(f"compensated QKV/Z needs the normalized paired prefill path at {name}")
            widths = (layer.in_proj_qkv.out_features, layer.in_proj_z.out_features)
            if (gate.up.size(0) != sum(widths) or gate.down.size(0) != layer.in_proj_z.in_features
                    or gate.codes.shape != (sum(widths), gate.down.size(0) // 2)):
                raise ValueError(f"calibration has incompatible QKV/Z geometry at {name}")
            def input_pair(x, out=None, scratch=None, gate=gate, widths=widths):
                return gate(x, out, scratch).split(widths, dim=-1)
            layer._axon_input_pair_gate = gate
            layer.svd_input_pair = layer.prefill_input_pair = input_pair
            if widths not in prepared:
                import json
                from .gdn_conv_norm import prepare_convolution
                maximum = json.loads((root / "runtime.json").read_text())["max_batch"]
                context = json.loads((root / "muxrt_model.json").read_text())["targets"]["cuda"]["context"]
                prepare_convolution(layer.conv1d.weight, maximum, context, row_gap=widths[1])
                prepared.add(widths)
            continue
        if (not hasattr(layer, "native_into") or layer.w.shape != (gate.up.size(0), gate.down.size(0))
                or gate.codes.shape != (gate.up.size(0), gate.down.size(0) // 2)):
            raise ValueError(f"incompatible calibrated gate/up projection at {name}")
        route = stage.get("eager_fp8", {})
        use_eager_fp8 = name in route.get("names", ())
        def forward(x, original=layer.forward, gate=gate, route=route, routed=use_eager_fp8):
            if (routed and x.ndim == 3 and x.size(0) == route["batch"]
                    and route["min_tokens"] <= x.size(1) <= route["max_tokens"]):
                return original(x)
            if x.dtype == torch.bfloat16 and x.numel() // x.size(-1) >= gate.minimum_rows:
                return gate(x)
            return original(x)
        layer.forward = forward
        layer.svd_prefill = gate
    return dict(operator="nvfp4-svd-gdn-pair" if recurrent else "nvfp4-svd-gate", rank=stage["rank"], layers=len(stage["names"]))
