"""Use block-scaled cuBLASLt with the global scale in the GEMM output epilogue."""

import ctypes as C
from collections import OrderedDict
from importlib.metadata import version

from safetensors.torch import load_file
import torch
from torchao.prototype.mx_formats.kernels import triton_quantize_nvfp4


class Matmul:
    def __init__(self, path):
        self.plans = OrderedDict()
        self.handle = C.c_void_p()
        self.lib = C.CDLL(str(path))
        ptr = C.c_void_p
        self.lib.create_handle.argtypes = [C.POINTER(ptr)]
        self.lib.create_plan.argtypes = [ptr, C.c_int, C.c_int, C.c_int, ptr, ptr, C.c_size_t, C.POINTER(ptr)]
        self.lib.run_plan.argtypes = [ptr] * 6 + [C.c_float, ptr, ptr, C.c_size_t, ptr]
        for name in ("release_handle", "release_plan"):
            fn = getattr(self.lib, name)
            fn.argtypes = [ptr]
            fn.restype = None
        self.scratch = torch.empty(16 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        rc = self.lib.create_handle(C.byref(self.handle))
        if rc:
            raise RuntimeError(f"cuBLASLt handle creation failed with status {rc}")

    def __del__(self):
        for plan in self.plans.values():
            self.lib.release_plan(plan)
        if self.handle:
            self.lib.release_handle(self.handle)

    def __call__(self, hidden, weights, scales, alpha):
        width = hidden.size(-1)
        rows = hidden.numel() // width
        blocks, codes = triton_quantize_nvfp4(hidden.reshape(rows, width).contiguous())
        shape = rows, weights.size(0), width
        plan = self.plans.get(shape)
        if plan is None:
            plan = C.c_void_p()
            rc = self.lib.create_plan(
                self.handle, *shape, blocks.data_ptr(), scales.data_ptr(), self.scratch.numel(), C.byref(plan)
            )
            if rc:
                raise RuntimeError(f"cuBLASLt NVFP4 plan for {shape} failed with status {rc}")
            self.plans[shape] = plan
            if len(self.plans) > 32:
                self.lib.release_plan(self.plans.popitem(last=False)[1])
        else:
            self.plans.move_to_end(shape)
        out = hidden.new_empty((*hidden.shape[:-1], weights.size(0)))
        rc = self.lib.run_plan(
            self.handle, plan, codes.data_ptr(), weights.data_ptr(), blocks.data_ptr(), scales.data_ptr(),
            alpha, out.data_ptr(), self.scratch.data_ptr(), self.scratch.numel(),
            torch.cuda.current_stream().cuda_stream,
        )
        if rc:
            raise RuntimeError(f"cuBLASLt NVFP4 GEMM failed with status {rc}")
        return out


def bind(model, root, stage):
    if list(torch.cuda.get_device_capability()) != stage["sm"]:
        raise ValueError("NVFP4 overlay targets a different device capability")
    if stage.get("torchao", version("torchao")) != version("torchao"):
        raise ValueError("the packaged NVFP4 block layout requires its matching torchao version")
    matmul = Matmul(root / "libnvfp4_matmul.so")
    data = load_file(str(root / "nvfp4_overlay.safetensors"), device="cuda")
    minimum = stage["minimum_rows"]
    for name in stage["names"]:
        layer = model.get_submodule(name)
        codes, scales = data[name + ".codes"], data[name + ".blocks"]
        if not hasattr(layer, "project_encoded") or layer.w.shape != (codes.size(0), 2 * codes.size(1)):
            raise ValueError("NVFP4 overlay shape does not match its FP8 projection")

        def forward(x, original=layer.forward, w=codes, s=scales, alpha=data[name + ".scale"].item()):
            if x.numel() // x.size(-1) < minimum or x.dtype != torch.bfloat16:
                return original(x)
            return matmul(x, w, s, alpha)

        layer.forward = forward
    return dict(operator="nvfp4-cublaslt-overlay", projections=len(stage["names"]), minimum_rows=minimum)
