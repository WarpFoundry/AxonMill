"""Capture a single-layer autoregressive proposal chain with a request-local KV prefix."""

import weakref

import torch


class GraphCache:
    def __init__(self, layer, capacity):
        self.keys = layer.keys.new_zeros((*layer.keys.shape[:-2], capacity, layer.keys.shape[-1]))
        self.values = layer.values.new_zeros((*layer.values.shape[:-2], capacity, layer.values.shape[-1]))

    def update(self, keys, values, *args, **kwargs):
        self.keys.index_copy_(-2, self.positions, keys)
        self.values.index_copy_(-2, self.positions, values)
        return self.keys, self.values


class DraftGraphs:
    """Seed length varies with acceptance. All graph shapes share the active request's KV."""

    def __init__(self, head, body, lm_head, width, capacity, *, token_map=None):
        self.head, self.body, self.lm_head = head, body, lm_head
        self.token_map = token_map
        self.width = width
        self.capacity = capacity
        self.graphs = {}
        self.slot = None
        self.active = None

    def release(self, cache):
        """Materialize the admitted prefix before an eager step or a graph owner change."""
        if self.active is None or self.active() is not cache:
            return
        if getattr(cache, "graph_length", None) is not None:
            count = cache.graph_length
            layer = cache.layers[0]
            layer.keys = self.slot.keys[:, :, :count].clone()
            layer.values = self.slot.values[:, :, :count].clone()
            cache.graph_length = None
        self.active = None

    def _activate(self, cache):
        layer = cache.layers[0]
        if self.slot is None:
            self.slot = GraphCache(layer, self.capacity)
            self.columns = torch.arange(self.capacity, device=layer.keys.device)
        if self.active and self.active() is cache and self.length == cache.get_seq_length():
            return
        previous = self.active() if self.active else None
        if previous is not None and previous is not cache:
            self.release(previous)
        n = cache.get_seq_length()
        self.slot.keys[:, :, :n].copy_(layer.keys)
        self.slot.values[:, :, :n].copy_(layer.values)
        self.active = weakref.ref(cache)

    def _record(self, hidden, shifted, offset, output, local):
        count = shifted.shape[1]
        positions = offset + local
        for i in range(self.width):
            self.slot.positions = positions
            allowed = self.columns[None, :] <= positions[:, None]
            mask = hidden.new_zeros(allowed.shape).masked_fill_(~allowed, torch.finfo(hidden.dtype).min)
            fused = self.head.fuse(self.body, hidden, shifted)
            hidden = self.head.block(self.body, fused, self.slot, positions[None], mask[None, None])
            shifted = self.lm_head(hidden).argmax(dim=-1)
            if self.token_map is not None:
                shifted = self.token_map[shifted]
            output[:, i:i+1].copy_(shifted)
            positions = (offset + count + i).view(1)
        self.slot.positions = None

    def _build(self, hidden, shifted):
        hidden = torch.empty_like(hidden).copy_(hidden)
        shifted = torch.empty_like(shifted).copy_(shifted)
        offset = self.columns.new_zeros(())
        local = self.columns[:shifted.shape[1]]
        output = shifted.new_empty((1, self.width))
        args = (hidden, shifted, offset, output, local)
        stream = torch.cuda.Stream(device=hidden.device)
        stream.wait_stream(torch.cuda.current_stream(hidden.device))
        with torch.cuda.stream(stream):
            self._record(*args)
        torch.cuda.current_stream(hidden.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self._record(*args)
        return graph, args

    def propose(self, cache, hidden, shifted):
        cursor, count = cache.get_seq_length(), shifted.shape[1]
        self._activate(cache)
        if count not in self.graphs:
            # Warmup writes from offset zero. Save a graph-owned prefix first.
            self.release(cache)
            self.graphs[count] = self._build(hidden, shifted)
            # Capture warmup used the shared KV slot at offset zero.
            self.active = None
            self._activate(cache)
        graph, (hidden_input, token_input, offset, output, _) = self.graphs[count]
        hidden_input.copy_(hidden)
        token_input.copy_(shifted)
        offset.fill_(cursor)
        graph.replay()
        self.length = cursor + count
        if hasattr(cache, "graph_length"):
            cache.graph_length = self.length
        else:
            cache.update(self.slot.keys[:, :, cursor:self.length], self.slot.values[:, :, cursor:self.length], 0)
        return output
