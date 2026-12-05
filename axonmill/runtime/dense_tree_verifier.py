"""Verify a static token tree in one dense causal target pass, then compact winning KV."""

import torch

from .dense_verifier import DenseTransaction, DenseVerifier
from .speculative_graph import TargetGraph


class TreeGraph(TargetGraph):
    def __init__(self, parents, *args, compact_columns=False, prediction_factory=None):
        super().__init__(*args, mirror_attention=False, prediction_factory=prediction_factory)
        if not parents or parents[0] != -1 or any(not 0 <= p < i for i, p in enumerate(parents[1:], 1)):
            raise ValueError("expected one root followed by children in topological order")
        self.parents = tuple(parents)
        self.compact_columns = compact_columns

    def _configure(self, source, ids, capacity):
        if ids.shape[1] != len(self.parents):
            raise ValueError("tree width differs from the captured layout")
        self.column_bank = None
        super()._configure(source, ids, capacity)
        if self.compact_columns:
            from .tree_kv_columns import ColumnBank
            self.column_bank = ColumnBank.from_layers(self.static.layers)
        width = len(self.parents)
        paths = []
        for node, parent in enumerate(self.parents):
            paths.append((paths[parent] if node else []) + [node])
        self.depths = ids.new_tensor([len(path) - 1 for path in paths])
        self.ancestors = torch.tensor([[index in path for index in range(width)] for path in paths],
                                      device=ids.device, dtype=torch.bool)

    def layout(self):
        # KV writes use one physical column per node. Siblings share rotary
        # depth and can only attend to the cached prefix and their own ancestors.
        column = self.columns - self.offset
        width = len(self.parents)
        visible = self.ancestors.index_select(1, column.clamp(0, width - 1))
        return self.offset + self.depths, (column < 0) | ((column < width) & visible)


class DenseTreeVerifier(DenseVerifier):
    def __init__(self, target, tap_layers, capacity, parents, *, compact_columns=False, prediction_factory=None):
        self.parents = tuple(parents)
        self.compact_columns = compact_columns
        super().__init__(target, tap_layers, capacity, prediction_factory=prediction_factory)

    def new_graph(self):
        return TreeGraph(self.parents, *self.graph_args, compact_columns=self.compact_columns,
                         prediction_factory=self.prediction_factory)

    def open(self):
        return TreeTransaction(self)


class TreeTransaction(DenseTransaction):
    def commit_tree(self, path):
        parents = self.verifier.parents
        edges = zip(path, path[1:])
        if not path or path[0] != 0 or any(not 0 < child < len(parents) or parents[child] != parent
                                           for parent, child in edges):
            raise ValueError("KV commit must follow a root-to-leaf prefix")
        start = self.cache.get_seq_length()
        for slot, node in enumerate(path):
            if slot == node:
                continue
            columns = self.verifier.graph.column_bank
            if columns is not None:
                columns.copy(start + slot, start + node)
                continue
            targets, sources = [], []
            for layer in self.verifier.graph.static.layers:
                for tensor in (layer.keys, layer.values):
                    targets.append(tensor[:, :, start + slot])
                    sources.append(tensor[:, :, start + node])
            torch._foreach_copy_(targets, sources)
        self.commit(len(path), len(parents))
