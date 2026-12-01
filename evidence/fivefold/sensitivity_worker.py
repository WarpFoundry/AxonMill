"""Measure subsets of an emitted overlay in one isolated evaluation worker."""

from inspect import signature

from .bank_worker import BankWorker


class SweepWorker(BankWorker):
    def __init__(self, context):
        super().__init__(context)
        self.overlays = {}
        if self.side == "candidate":
            stage, = (s for s in self.recipe["bindings"] if s["module"] == "nvfp4_overlay")
            for name in stage["names"]:
                layer = self.model.get_submodule(name)
                native = layer.forward
                fallback = signature(native).parameters["original"].default
                self.overlays[name] = layer, native, fallback

    def step(self, state):
        if state.task == "bank-score" and self.side == "candidate":
            use = set(state.data["enabled"])
            if not use <= self.overlays.keys():
                raise ValueError("unknown overlay name")
            for name, (layer, native, fallback) in self.overlays.items():
                layer.forward = native if name in use else fallback
        return super().step(state)


def build(context):
    return SweepWorker(context)
