"""Dispatch a calibrated-per-row INT8 projection for one or four input rows."""

import ctypes
import torch


def library(path):
    lib = ctypes.CDLL(str(path))
    lib.int8_project.argtypes = (
        [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    )
    lib.int4_project.argtypes = lib.int8_project.argtypes
    return lib


class Projection:
    def __init__(self, lib, layer, weight, bits=8, *, packed=None):
        self.lib = lib
        self.original = layer.forward
        self.width = weight.size(1)
        n = weight.size(0)
        self.project = lib.int8_project if bits == 8 else lib.int4_project
        if packed is not None:
            self.weight, self.scales = packed
            if (bits != 8 or self.weight.dtype != torch.int8 or self.scales.dtype != torch.float32
                    or self.weight.shape != weight.shape or self.scales.shape != (n,)
                    or any(t.device != weight.device or not t.is_contiguous()
                           for t in (self.weight, self.scales))):
                raise ValueError("invalid packed INT8 projection layout")
        else:
            self._pack(weight, bits)
        self.scratch = torch.empty(
            (4, weight.shape[1]), device=weight.device, dtype=torch.int8
        )
        self.x_scales = self.scales.new_empty(4)

    def _pack(self, weight, bits):
        n = weight.size(0)
        if bits == 4:
            if self.width % 64:
                raise ValueError("INT4 requires complete 64-weight groups")
            self.scales = weight.new_empty((n, self.width // 64), dtype=torch.float32)
            self.weight = weight.new_empty((n, self.width // 2), dtype=torch.uint8)
        elif bits == 8:
            self.scales = weight.new_empty(n, dtype=torch.float32)
            self.weight = torch.empty_like(weight, dtype=torch.int8)
        else:
            raise ValueError("unsupported weight precision")
        for start in range(0, n, 4096):
            part = weight[start : start + 4096].float()
            if bits == 4:
                grouped = part.reshape(len(part), self.width // 64, 64)
                scales = grouped.abs().amax(-1).clamp_min(1e-12) / 7
                codes = (
                    (grouped / scales[:, :, None]).round().clamp(-7, 7).to(torch.int16)
                    + 8
                ).reshape(len(part), -1, 8)
                packed = (codes[:, :, :4] | (codes[:, :, 4:] << 4)).reshape(
                    len(part), -1
                )
            else:
                scales = part.abs().amax(-1).clamp_min(1e-12) / 127
                packed = (part / scales[:, None]).round().clamp(-127, 127)
            self.scales[start : start + len(part)].copy_(scales)
            self.weight[start : start + len(part)].copy_(packed)

    def __call__(self, x):
        n, k = self.weight.size(0), self.width
        rows = x.numel() // k
        if rows not in (1, 4) or x.dtype != torch.bfloat16:
            return self.original(x)
        x = x.contiguous()
        out = x.new_empty((*x.shape[:-1], n))
        return self.into(x, out)

    def into(self, x, out):
        n, k = self.weight.size(0), self.width
        rows = x.numel() // k
        rc = self.project(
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
        weight = getattr(layer, "decode_weight", None)
        if weight is None:
            continue
        if (
            weight.ndim != 2
            or not weight.is_contiguous()
            or weight.size(1) % 4
            or weight.size(1) > 65536
        ):
            raise ValueError("small-row INT8 requires an aligned dense projection")
        layer.forward = Projection(lib, layer, weight, stage.get("bits", 8))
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
        head.forward = Projection(
            lib,
            head,
            head.weight.detach(),
            stage.get("head_bits", stage.get("bits", 8)),
        )
        count += 1
    if not count:
        raise ValueError("no compatible packaged projections for INT8 decode")
    return dict(
        operator="small-batch-dp4a",
        bits=stage.get("bits", 8),
        bound_layers=count,
        batches=[1, 4],
    )
