"""Use the same fused residual arithmetic for DFlash target prefill and verification."""
from types import SimpleNamespace

from .dense_verifier import DenseVerifier
from .eagle3_residual import ResidualTarget


def fused_verifier(model, capacity, *, grouped_query_rows=False, prediction_factory=None):
    if grouped_query_rows:
        from .masked_query_groups import bind
        bind(model)
    body = ResidualTarget(model.model, capacity, grouped_query_rows=grouped_query_rows)
    head = model.get_output_embeddings()
    target = SimpleNamespace(config=model.config, model=body, get_output_embeddings=lambda: head)
    graph = None

    def open_request(taps, width, length, parents=None):
        nonlocal graph
        if length + width > capacity:
            return None
        if graph is None:
            if parents:
                from .dense_tree_verifier import DenseTreeVerifier
                graph = DenseTreeVerifier(target, tuple(taps), capacity, parents, prediction_factory=prediction_factory)
            else:
                graph = DenseVerifier(target, tuple(taps), capacity, prediction_factory=prediction_factory)
        slot = graph.open()

        cache = slot.cache

        def prefill(ids):
            hidden, features = body.forward_tapped(ids, cache, tuple(taps))
            return head(hidden[:, -1:]).argmax(-1), features

        slot.prefill = prefill
        return slot

    return open_request


def grouped_residual_verifier(model, capacity, *, prediction_factory=None):
    """Bind shared masked query rows to the dense residual verifier."""
    return fused_verifier(model, capacity, grouped_query_rows=True, prediction_factory=prediction_factory)
