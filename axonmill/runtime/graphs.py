"""Reuse a captured decode MLP across sessions in one isolated model worker."""

import torch


def bind(model, root, stage):
    count = 0
    batches = frozenset(stage.get("batches", [1]))

    def wrap(layer):
        original = layer.forward
        storage = {}

        def forward(x):
            if x.ndim != 3 or x.size(1) != 1 or x.size(0) not in batches:
                return original(x)
            batch = x.size(0)
            if batch not in storage:
                static = x.clone()
                # Initialize lazy library handles before capture. All work from the eager
                # stream finishes before capture and neither branch retains request state.
                out = torch.empty_like(original(static))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out.copy_(original(static))
                storage[batch] = static, out, graph
            static, out, graph = storage[batch]
            static.copy_(x)
            graph.replay()
            return out.clone()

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
