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
    def __init__(self, target, tap_layers, capacity):
        self.config = target.config.get_text_config()
        template = DynamicCache(config=self.config)
        if not template.layers or any(type(layer) is not DynamicLayer for layer in template.layers):
            raise ValueError('resident graph storage requires dense full-attention KV layers')
        self.graph = TargetGraph(target.model, target.get_output_embeddings(), tap_layers, mirror_attention=False)
        self.capacity = capacity
        self.owner = None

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
        _, predictions, taps = v.graph.verify(self.cache, ids, v.capacity)
        return predictions, taps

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
