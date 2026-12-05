"""Keep the active request's accepted KV in a dense CUDA verifier until a context switch."""

import weakref

from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer

from .speculative_graph import TargetGraph


class CursorCache(DynamicCache):
    """Prefill uses ordinary KV storage. Replay advances the visible prefix in the graph."""
    graph_length = None

    def get_seq_length(self, layer_idx=0):
        if self.graph_length is not None:
            return self.graph_length
        return super().get_seq_length(layer_idx)


class DenseVerifier:
    def __init__(self, target, tap_layers, capacity, *, variable_width=False, prediction_factory=None):
        self.prediction_factory = prediction_factory
        self.config = target.config.get_text_config()
        template = DynamicCache(config=self.config)
        if not template.layers or any(type(layer) is not DynamicLayer for layer in template.layers):
            raise ValueError('resident graph storage requires dense full-attention KV layers')
        self.graph_args = (target.model, target.get_output_embeddings(), tap_layers)
        self.shared_attention = {} if variable_width else None
        self.graphs = {}
        self.graph = self.new_graph()
        self.capacity = capacity
        self.owner = None

    def new_graph(self):
        return TargetGraph(*self.graph_args, mirror_attention=False, shared_attention=self.shared_attention,
                           prediction_factory=self.prediction_factory)

    def select_width(self, width):
        if self.shared_attention is not None:
            if width not in self.graphs:
                self.graphs[width] = self.new_graph()
            self.graph = self.graphs[width]

    def materialize(self, cache):
        if cache.graph_length is None:
            return
        n = cache.get_seq_length()
        for layer, slot in zip(cache.layers, self.graph.static.layers, strict=True):
            layer.keys = slot.keys[:, :, :n].clone()
            layer.values = slot.values[:, :, :n].clone()
        cache.graph_length = None

    def activate(self, cache):
        previous = self.owner() if self.owner else None
        if previous is cache:
            return
        if previous is not None:
            self.materialize(previous)
        for graph in self.graphs.values():
            graph.active = None
        self.owner = weakref.ref(cache)

    def open(self):
        return DenseTransaction(self)


class DenseTransaction:
    fixed_width = True

    def __init__(self, verifier):
        self.verifier = verifier
        self.cache = CursorCache(config=verifier.config)

    def verify(self, ids):
        v = self.verifier
        v.activate(self.cache)
        v.select_width(ids.shape[1])
        _, predictions, taps = v.graph.verify(self.cache, ids, v.capacity)
        return predictions, taps

    def verify_prefix(self, ids, graph_width):
        # The caller retains its natural draft length. Causal masking prevents
        # trailing input positions from contributing to earlier predictions.
        from torch.nn.functional import pad

        length = ids.shape[1]
        predictions, taps = self.verify(pad(ids, (0, graph_width - length), value=0))
        return predictions[:, :length], tuple(tap[:, :length] for tap in taps)

    def commit(self, consumed, width):
        self.cache.graph_length = self.cache.get_seq_length() + consumed
        self.verifier.graph.cached_length = self.cache.graph_length

    def finish_graph(self):
        if self.verifier.owner and self.verifier.owner() is self.cache:
            self.verifier.materialize(self.cache)
            self.verifier.owner = None

    def close(self):
        if self.verifier.owner and self.verifier.owner() is self.cache:
            self.verifier.owner = None
