"""Route pre-encoded E4M3 projections through native block-scaled tensor cores."""

import torch
import triton

from .blockscaled_matmul import Matmul
from .fp8 import FP8Linear


def bind(model, root, stage):
    if torch.cuda.get_device_capability() != (12, 0):
        raise ValueError("the native MXFP8 plan was validated on SM120")
    layers = [layer for layer in model.modules() if isinstance(layer, FP8Linear)
              and layer.w.is_contiguous() and layer.in_features % 128 == 0
              and layer.out_features % 16 == 0]
    if not layers:
        raise ValueError("no packaged E4M3 projections fit the block-scaled layout")
    maximum = stage["maximum_rows"]
    minimum = stage.get("minimum_rows", 17)
    direct_minimum = stage.get("direct_minimum_rows", minimum)
    def scale_bytes(rows, width):
        return triton.cdiv(rows, 128) * 128 * triton.cdiv(width // 32, 4) * 4

    size = max(scale_bytes(max(maximum, l.out_features), l.in_features) for l in layers)
    scales = torch.full((size,), 127, device=layers[0].w.device, dtype=torch.uint8)
    matmul = Matmul(root / "libmxfp8_matmul.so")

    routes = {}
    if "b12x" in stage:
        from .b12x import prepare
        routes = prepare(layers, scales, stage["b12x"])

    def projection(layer):
        original = layer.project_encoded
        alpha = (layer.s * layer.x_scale).item()
        tiles = routes.get((layer.out_features, layer.in_features), {})
        tensor_scale = (layer.s * layer.x_scale).flatten().contiguous() if tiles else None

        def project(a, out):
            plan = tiles.get(a.size(0))
            if plan is None:
                matmul.project(a, layer.w, scales, scales, alpha, layer.in_features, out)
            else:
                compiled, sm, sn, sk = plan
                compiled(a, layer.w, out, sm, sn, sk, scales.data_ptr(), scales.data_ptr(), tensor_scale)

        def into(a, out):
            physical = a.size(0)
            if (out.dtype != torch.bfloat16 or a.dtype != layer.w.dtype or not a.is_contiguous()
                    or physical > maximum or physical % 16 or physical < direct_minimum):
                return False
            project(a, out)
            return True

        layer.native_into = into
        def run(a, rows, prefix, dtype):
            physical = a.size(0)
            if (dtype != torch.bfloat16 or a.dtype != layer.w.dtype or not a.is_contiguous()
                    or physical > maximum or physical % 16 or physical < minimum):
                return original(a, rows, prefix, dtype)
            out = torch.empty((physical, layer.out_features), device=a.device, dtype=dtype)
            project(a, out)
            return out[:rows].view(*prefix, layer.out_features)
        return run

    for layer in layers:
        layer.project_encoded = projection(layer)
    return dict(operator="native-mxfp8", bound_layers=len(layers), scale_bytes=size)
