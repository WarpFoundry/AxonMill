"""Reuse a captured decode MLP across sessions in one isolated model worker."""

import torch


def bind(model, root, stage):
    count = 0
    batches = frozenset(stage.get("batches", [1]))
    widths = frozenset(stage.get("widths", [1]))

    def wrap(layer):
        original = layer.forward
        storage = {}

        def forward(x):
            if x.ndim != 3 or x.size(1) not in widths or x.size(0) not in batches:
                return original(x)
            shape = x.shape[:2]
            if shape not in storage:
                static = x.clone()
                # Initialize lazy library handles before capture. All work from the eager
                # stream finishes before capture and neither branch retains request state.
                out = torch.empty_like(original(static))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out.copy_(original(static))
                storage[shape] = static, out, graph
            static, out, graph = storage[shape]
            static.copy_(x)
            graph.replay()
            return out.clone()

        return forward

    for layer in list(model.modules()):
        if hasattr(layer, "down_proj") and (
            hasattr(layer, "gate_proj") or hasattr(layer, "gate_up")
        ):
            layer.forward = wrap(layer)
            if stage.get("prewarm"):
                projection = layer.gate_proj if hasattr(layer, "gate_proj") else layer.gate_up
                with torch.inference_mode():
                    for batch in sorted(batches):
                        for width in sorted(widths):
                            probe = projection.weight.new_zeros((batch, width, projection.in_features))
                            layer(probe)
            count += 1
    if not count:
        raise ValueError("no compatible decode MLP")
    return {"operator": "decode-mlp-graph", "bound_layers": count}
