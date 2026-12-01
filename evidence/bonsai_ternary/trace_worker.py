"""Collect a CUDA-only trace for one ordinary cached MuxRT decode step."""
import ctypes
import os
import re
from pathlib import Path

import torch

from .model import Worker


class TraceWorker(Worker):
    def __init__(self, context):
        super().__init__(context)
        self.probe = ctypes.CDLL(os.environ["BONSAI_TRACE_LIB"])
        self.probe.begin_trace.argtypes = [ctypes.c_char_p]

    def open(self, task, data):
        state = super().open(task, data)
        state.trace_id = data.get("trace_id", "")
        return state

    def step(self, state):
        if not state.trace_id or len(state.generated) != 3:
            return super().step(state)
        if not re.fullmatch(r"(dense|packed)-b(1|4)-r[1-3]", state.trace_id):
            raise ValueError("unknown trace case")
        path = Path(os.environ["BONSAI_TRACE_DIR"]) / (state.trace_id + ".tsv")
        torch.cuda.synchronize()
        rc = self.probe.begin_trace(os.fsencode(path))
        if rc:
            raise RuntimeError(f"begin_trace failed ({rc})")
        try:
            return super().step(state)
        finally:
            torch.cuda.synchronize()
            rc = self.probe.end_trace()
            if rc:
                raise RuntimeError(f"end_trace failed ({rc})")


def build(context):
    return TraceWorker(context)
