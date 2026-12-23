"""Retain the active Qwen3.5 request's attention and recurrent verification state."""

import torch

from . import speculative_gdn
from .speculative_graph import TargetGraph


class ResidentHybridGraph(TargetGraph):
    def __init__(self, body, lm_head, tap_layers=()):
        super().__init__(body, lm_head, tap_layers, mirror_attention=False)
        self.commits = {}

    def _configure(self, source, ids, capacity):
        if self.active and self.active() is not None:
            self.release(self.active())
        self.commits.clear()
        super()._configure(source, ids, capacity)

    def release(self, cache):
        """Materialize this request's accepted prefix before a switch or eager tail."""
        if self.active is None or self.active() is not cache or cache.graph_length is None:
            return
        n = cache.graph_length
        for idx in self.attention:
            source, destination = self.static.layers[idx], cache.layers[idx]
            destination.keys = source.keys[:, :, :n].clone()
            destination.values = source.values[:, :, :n].clone()
        self._copy_recurrent(self.static, cache)
        for idx in self.recurrent:
            cursor = getattr(cache.layers[idx], "cumulative_length_linear", None)
            if cursor is not None:
                cursor.fill_(n)
        cache.graph_length = None
        self.active = None

    def _activate(self, cache):
        previous = self.active() if self.active else None
        if previous is not None and previous is not cache:
            self.release(previous)
        super()._activate(cache)

    def commit(self, cache, accepted_inputs):
        if self.active() is not cache:
            raise ValueError("the request does not own the speculative block")
        if accepted_inputs not in self.commits:
            commit = torch.cuda.CUDAGraph()
            with torch.cuda.graph(commit):
                speculative_gdn.commit_block(self.static, accepted_inputs)
            self.commits[accepted_inputs] = commit
        self.commits[accepted_inputs].replay()
        self.static._axon_verification = None
        cache.graph_length = cache.get_seq_length() + accepted_inputs
        self.cached_length = cache.graph_length
