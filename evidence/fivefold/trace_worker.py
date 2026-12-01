"""Collect one phase of device activity from a normal MuxRT generation request."""

import ctypes
import json
import os
from pathlib import Path

import torch

from .model import Worker


class TraceWorker(Worker):
    def __init__(self, context):
        super().__init__(context)
        self.probe = ctypes.CDLL(os.environ["AXON_ACTIVITY_LIB"])
        self.probe.begin_trace.argtypes = [ctypes.c_char_p]
        manifest = context["root"] / "muxrt_model.json"
        self.role = json.loads(manifest.read_text())["model"]

    def open(self, task, data):
        state = super().open(task, data)
        state.trace_panel = data.get("trace_panel")
        return state

    def step(self, state):
        if state.trace_panel not in ("short", "long") or len(state.generated) not in (
            0,
            3,
        ):
            return super().step(state)
        phase = "decode" if state.generated else "prefill"
        case = f"{self.role}-{state.trace_panel}-b{len(state.lengths)}-{phase}.tsv"
        torch.cuda.synchronize()
        error = self.probe.begin_trace(
            os.fsencode(Path(os.environ["AXON_TRACE_DIR"]) / case)
        )
        if error:
            raise RuntimeError(f"activity trace did not start: {error}")
        try:
            return super().step(state)
        finally:
            torch.cuda.synchronize()
            error = self.probe.end_trace()
            if error:
                raise RuntimeError(f"activity trace was incomplete: {error}")


def build(context):
    return TraceWorker(context)
