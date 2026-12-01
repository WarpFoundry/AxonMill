"""Dispatch a calibrated-per-row INT8 projection for one or four input rows."""

import ctypes
import torch


def library(path):
    lib = ctypes.CDLL(str(path))
    lib.int8_project.argtypes = (
        [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    )
    return lib


class Projection:
    def __init__(self, lib, layer, weight):
        self.lib = lib
        self.original = layer.forward
        self.scales = weight.new_empty(weight.size(0), dtype=torch.float32)
        self.weight = torch.empty_like(weight, dtype=torch.int8)
        for start in range(0, len(weight), 4096):
            part = weight[start : start + 4096].float()
            scales = part.abs().amax(-1).clamp_min(1e-12) / 127
            self.scales[start : start + len(part)].copy_(scales)
            self.weight[start : start + len(part)].copy_(
                (part / scales[:, None]).round().clamp(-127, 127)
            )
        self.scratch = torch.empty(
            (4, weight.shape[1]), device=weight.device, dtype=torch.int8
        )
        self.x_scales = self.scales.new_empty(4)

    def __call__(self, x):
        n, k = self.weight.shape
        rows = x.numel() // k
        if rows not in (1, 4) or x.dtype != torch.bfloat16:
            return self.original(x)
        x = x.contiguous()
        out = x.new_empty((*x.shape[:-1], n))
        rc = self.lib.int8_project(
            x.data_ptr(),
            self.weight.data_ptr(),
            self.scales.data_ptr(),
            self.scratch.data_ptr(),
            self.x_scales.data_ptr(),
            out.data_ptr(),
            rows,
            k,
            n,
            torch.cuda.current_stream().cuda_stream,
        )
        if rc:
            raise RuntimeError(f"small-row INT8 kernel failed with CUDA status {rc}")
        return out


def bind(model, root, stage):
    if stage["sm"] != "sm_%d%d" % torch.cuda.get_device_capability():
        raise ValueError("INT8 package targets a different GPU ISA")
    lib = library(root / "libint8_decode.so")
    count = 0
    for layer in model.modules():
        if getattr(layer, "decode", None) != "bf16-cache":
            continue
        weight = layer.decode_weight
        if (
            weight.ndim != 2
            or not weight.is_contiguous()
            or weight.size(1) % 4
            or weight.size(1) > 65536
        ):
            raise ValueError("small-row INT8 requires an aligned dense projection")
        layer.forward = Projection(lib, layer, weight)
        count += 1
    if stage.get("include_head"):
        head = model.get_output_embeddings()
        if (
            type(head) is not torch.nn.Linear
            or head.bias is not None
            or head.weight.dtype != torch.bfloat16
            or not head.weight.is_contiguous()
            or head.in_features % 4
            or head.in_features > 65536
        ):
            raise ValueError("incompatible BF16 vocabulary projection")
        head.forward = Projection(lib, head, head.weight.detach())
        count += 1
    if not count:
        raise ValueError("no compatible packaged projections for INT8 decode")
    return dict(operator="int8-dp4a", bound_layers=count, batches=[1, 4])
