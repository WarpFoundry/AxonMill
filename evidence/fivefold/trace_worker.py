"""Collect one phase of device activity from a normal MuxRT generation request."""

import ctypes
import cProfile
import pstats
import json
import os
from pathlib import Path

import torch

from .model import Worker


class TraceWorker(Worker):
    def __init__(self, context):
        super().__init__(context)
        self.host = os.environ.get("AXON_HOST_PROFILE") == "1"
        if not self.host:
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
        if self.host:
            profiler = cProfile.Profile()
            result = profiler.runcall(super().step, state)
            stats = pstats.Stats(profiler).strip_dirs()
            rows = []
            for (file, line, function), (primitive, calls, own, cumulative, _) in stats.stats.items():
                rows.append(dict(file=file, line=line, function=function, calls=calls,
                                 own_ms=own * 1000, cumulative_ms=cumulative * 1000))
            path = Path(os.environ["AXON_TRACE_DIR"]) / (case[:-4] + ".host.json")
            path.write_text(json.dumps(dict(calls=stats.total_calls, elapsed_ms=stats.total_tt * 1000,
                by_self=sorted(rows, key=lambda r: -r["own_ms"])[:20],
                by_cumulative=sorted(rows, key=lambda r: -r["cumulative_ms"])[:20]), indent=2) + "\n")
            return result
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
