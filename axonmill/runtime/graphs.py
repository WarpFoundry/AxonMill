"""Reuse a captured decode MLP across sessions in one isolated model worker."""

import torch


def bind(model, root, stage):
    count = 0

    def wrap(layer):
        original = layer.forward
        storage = {}

        def forward(x):
            if x.shape[:-1] != (1, 1):
                return original(x)
            if not storage:
                static = x.clone()
                # Initialize lazy library handles before capture. All work from the eager
                # stream finishes before capture and neither branch retains request state.
                original(static)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = original(static)
                storage.update(static=static, out=out, graph=graph)
            storage["static"].copy_(x)
            storage["graph"].replay()
            return storage["out"].clone()

        return forward

    for layer in list(model.modules()):
        if hasattr(layer, "down_proj") and (
            hasattr(layer, "gate_proj") or hasattr(layer, "gate_up")
        ):
            layer.forward = wrap(layer)
            count += 1
    if not count:
        raise ValueError("no compatible decode MLP")
    return {"operator": "decode-mlp-graph", "bound_layers": count}
