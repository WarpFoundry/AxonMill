"""Cache cuBLASLt plans and dispatch on the current CUDA stream."""

import ctypes as C
from collections import OrderedDict

import torch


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

    def project(self, codes, weights, blocks, scales, alpha, width, out):
        rows = codes.size(0)
        shape = rows, weights.size(0), width
        plan = self.plans.get(shape)
        if plan is None:
            plan = C.c_void_p()
            rc = self.lib.create_plan(
                self.handle, *shape, blocks.data_ptr(), scales.data_ptr(), self.scratch.numel(), C.byref(plan)
            )
            if rc:
                raise RuntimeError(f"cuBLASLt block-scaled plan for {shape} failed with status {rc}")
            self.plans[shape] = plan
            if len(self.plans) > 32:
                self.lib.release_plan(self.plans.popitem(last=False)[1])
        else:
            self.plans.move_to_end(shape)
        rc = self.lib.run_plan(
            self.handle, plan, codes.data_ptr(), weights.data_ptr(), blocks.data_ptr(), scales.data_ptr(),
            alpha, out.data_ptr(), self.scratch.data_ptr(), self.scratch.numel(),
            torch.cuda.current_stream().cuda_stream,
        )
        if rc:
            raise RuntimeError(f"cuBLASLt block-scaled GEMM failed with status {rc}")
        return out
