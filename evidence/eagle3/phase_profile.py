"""Collect per-request timing on the worker's CUDA stream for EAGLE3 diagnostics."""

from collections import defaultdict
from time import perf_counter_ns

import torch

from .eagle3_decoder import bind as build


class PhaseTimings:
    def __init__(self):
        self.events = defaultdict(list)
        self.cpu_ns = defaultdict(int)

    def measure(self, label, function, *args, **kwargs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        cpu_begin = perf_counter_ns()
        result = function(*args, **kwargs)
        self.cpu_ns[label] += perf_counter_ns() - cpu_begin
        end.record()
        self.events[label].append((start, end))
        return result

    def finish(self):
        torch.cuda.current_stream().synchronize()
        return {
            label: {
                "calls": len(pairs),
                "cuda_ms": sum(start.elapsed_time(end) for start, end in pairs),
                "cpu_ms": self.cpu_ns[label] / 1e6,
            }
            for label, pairs in self.events.items()
        }


def bind(target, context, options):
    decoder = build(target, context, options)
    active = None

    def wrap(owner, key, label):
        original = getattr(owner, key)

        def measured(*args, **kwargs):
            return active.measure(label, original, *args, **kwargs)

        setattr(owner, key, measured)

    wrap(decoder.proposals, "propose", "draft_chain")
    wrap(decoder.head, "prime", "draft_seed")
    wrap(decoder.target_graph.graph, "verify", "target_verify")
    open_slot = decoder.target_graph.open

    def slot():
        result = open_slot()
        wrap(result, "commit", "cache_commit")
        return result

    decoder.target_graph.open = slot
    step = decoder.step

    def one_step(session):
        nonlocal active
        if hasattr(session, "fallback"):
            return step(session)
        if not hasattr(session, "timings"):
            session.timings = PhaseTimings()
        label = "decode_step" if session.emitted else "prefill_step"
        active = session.timings
        try:
            result = active.measure(label, step, session)
            if "output" in result:
                result["output"]["phases"] = active.finish()
            return result
        finally:
            active = None

    decoder.step = one_step
    return decoder
