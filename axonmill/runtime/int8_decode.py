"""Dispatch a quantized projection for one or four input rows."""

import ctypes
import torch


def library(path):
    lib = ctypes.CDLL(str(path))
    lib.int8_project.argtypes = (
        [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    )
    lib.int4_project.argtypes = lib.int8_project.argtypes
    return lib


def packed_layout(rows, width, bits):
    if bits == 8:
        return (rows, width), (rows,), torch.int8
    if bits == 4 and width % 64 == 0:
        return (rows, width // 2), (rows, width // 64), torch.uint8
    raise ValueError("expected INT8 rows or INT4 rows in complete groups of 64")


def encode_rows(block, bits):
    part = block.float()
    if bits == 8:
        scales = part.abs().amax(-1).clamp_min(1e-12) / 127
        return (part / scales[:, None]).round().clamp(-127, 127).to(torch.int8), scales
    if bits != 4 or part.size(1) % 64:
        raise ValueError("INT4 rows require complete groups of 64")
    grouped = part.reshape(len(part), -1, 64)
    scales = grouped.abs().amax(-1).clamp_min(1e-12) / 7
    codes = ((grouped / scales[:, :, None]).round().clamp(-7, 7).to(torch.int16) + 8).reshape(len(part), -1, 8)
    packed = (codes[:, :, :4] | (codes[:, :, 4:] << 4)).reshape(len(part), -1)
    return packed.to(torch.uint8), scales


class Projection:
    def __init__(self, lib, layer, weight, bits=8, *, packed=None):
        self.lib = lib
        self.original = layer.forward
        self.width = weight.size(1)
        n = weight.size(0)
        self.project = lib.int8_project if bits == 8 else lib.int4_project
        code_shape, scale_shape, code_dtype = packed_layout(n, self.width, bits)
        if packed is not None:
            self.weight, self.scales = packed
            if (self.weight.dtype != code_dtype or self.scales.dtype != torch.float32
                    or self.weight.shape != code_shape or self.scales.shape != scale_shape
                    or any(t.device != weight.device or not t.is_contiguous()
                           for t in (self.weight, self.scales))):
                raise ValueError(f"invalid packed INT{bits} projection layout")
        else:
            self.scales = weight.new_empty(scale_shape, dtype=torch.float32)
            self.weight = weight.new_empty(code_shape, dtype=code_dtype)
            for start in range(0, n, 4096):
                block = weight[start:start + 4096]
                codes, scales = encode_rows(block, bits)
                self.weight[start:start + len(block)].copy_(codes)
                self.scales[start:start + len(block)].copy_(scales)
        self.scratch = torch.empty(
            (4, weight.shape[1]), device=weight.device, dtype=torch.int8
        )
        self.x_scales = self.scales.new_empty(4)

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
            raise RuntimeError(f"small-row projection kernel failed with CUDA status {rc}")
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
