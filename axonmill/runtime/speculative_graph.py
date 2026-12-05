"""Replay fixed-width text verification on CUDA with per-request dynamic caches."""

import copy
from types import MethodType
import weakref

import torch

from . import speculative_gdn


class TargetGraph:
    """Capture one block shape per decoder; returned tensors live until the next replay."""

    def __init__(self, body, lm_head, tap_layers=(), *, mirror_attention=True, shared_attention=None,
                 prediction_factory=None):
        self.prediction_factory = prediction_factory
        self.shared_attention = shared_attention
        self.mirror_attention = mirror_attention
        self.body = body
        self.lm_head = lm_head
        self.tap_layers = tuple(tap_layers)
        self.shape = None
        self.active = None
        self.graph = None

    def _configure(self, source, ids, capacity):
        batch, width = ids.shape
        if batch != 1:
            raise ValueError("the captured verifier takes one request at a time")
        self.graph = None
        self.active = None
        self.predict = self.prediction_factory(width) if self.prediction_factory else self._greedy
        self.static = copy.copy(source)
        self.static.layers = [copy.deepcopy(layer) if hasattr(layer, "conv_states") else copy.copy(layer)
                              for layer in source.layers]
        self.static._axon_verification = None
        self.static._axon_prefix_states = {}
        self.static._axon_capture_inputs = {}
        self.attention = []
        self.recurrent = []
        self.inputs = torch.empty_like(ids)
        self.offset = torch.zeros((), device=ids.device, dtype=ids.dtype)
        self.local = torch.arange(width, device=ids.device)
        self.positions = torch.empty_like(self.local)
        self.columns = torch.arange(capacity, device=ids.device)
        self.kv_outputs = {}
        for idx, layer in enumerate(self.static.layers):
            if hasattr(layer, "conv_states"):
                self.recurrent.append(idx)
                continue
            self.attention.append(idx)
            keys, values = layer.keys, layer.values
            if self.shared_attention is not None and idx in self.shared_attention:
                layer.keys, layer.values = self.shared_attention[idx]
            else:
                layer.keys = keys.new_zeros((*keys.shape[:-2], capacity, keys.shape[-1]))
                layer.values = values.new_zeros((*values.shape[:-2], capacity, values.shape[-1]))
                if self.shared_attention is not None:
                    self.shared_attention[idx] = layer.keys, layer.values

            def update(slot, k, v, *args, index=idx, **kwargs):
                slot.keys.index_copy_(-2, self.positions, k)
                slot.values.index_copy_(-2, self.positions, v)
                if self.mirror_attention:
                    self.kv_outputs[index] = (k, v)
                return slot.keys, slot.values

            layer.update = MethodType(update, layer)
            # The mask and write cursor define the active prefix in fixed attention storage.
            layer.crop = lambda _: None
        self.shape = (capacity, width)

    def _copy_recurrent(self, source, destination):
        inputs, outputs = [], []
        for idx in self.recurrent:
            for name in ("conv_states", "recurrent_states"):
                inputs.append(speculative_gdn._slot(source.layers[idx], name))
                outputs.append(speculative_gdn._slot(destination.layers[idx], name))
        if outputs:
            torch._foreach_copy_(outputs, inputs)

    def _activate(self, cache):
        if (self.active is not None and self.active() is cache and
                self.cached_length == cache.get_seq_length()):
            return
        for idx in self.attention:
            source, slot = cache.layers[idx], self.static.layers[idx]
            n = source.keys.shape[-2]
            slot.keys[:, :, :n].copy_(source.keys)
            slot.values[:, :, :n].copy_(source.values)
        self._copy_recurrent(cache, self.static)
        self.active = weakref.ref(cache)
        self.cached_length = cache.get_seq_length()

    def layout(self):
        return self.positions, self.columns[None, :] <= self.positions[:, None]

    def _greedy(self, hidden):
        return self.lm_head(hidden).argmax(dim=-1)

    def _forward(self):
        self.positions.copy_(self.local + self.offset)
        rotary_positions, allowed = self.layout()
        dtype = self.body.embed_tokens.weight.dtype
        mask = torch.zeros(allowed.shape, device=allowed.device, dtype=dtype)
        mask.masked_fill_(~allowed, torch.finfo(dtype).min)
        if self.recurrent:
            speculative_gdn.begin_block(self.static)
        if hasattr(self.body, "forward_tapped"):
            hidden, features = self.body.forward_tapped(self.inputs, self.static, self.tap_layers,
                                                       positions=rotary_positions[None], mask=mask[None, None])
            return hidden, self.predict(hidden), features
        taps = {}
        handles = []
        for idx in self.tap_layers:
            def collect(_layer, _args, output, index=idx):
                taps[index] = output[0] if isinstance(output, tuple) else output
            handles.append(self.body.layers[idx].register_forward_hook(collect))
        try:
            hidden = self.body(input_ids=self.inputs, past_key_values=self.static, use_cache=True,
                               attention_mask=mask[None, None], position_ids=rotary_positions[None]).last_hidden_state
        finally:
            for handle in handles:
                handle.remove()
        return hidden, self.predict(hidden), tuple(taps[idx] for idx in self.tap_layers)

    def verify(self, cache, ids, capacity):
        cursor = cache.get_seq_length()
        if cursor + ids.shape[1] > capacity:
            raise ValueError("verification exceeds captured attention capacity")
        if (capacity, ids.shape[1]) != self.shape:
            self._configure(cache, ids, capacity)
        self._activate(cache)
        self.inputs.copy_(ids)
        self.offset.fill_(cursor)
        if self.graph is None:
            stream = torch.cuda.Stream(device=ids.device)
            stream.wait_stream(torch.cuda.current_stream(ids.device))
            with torch.cuda.stream(stream):
                self.result = self._forward()
            torch.cuda.current_stream(ids.device).wait_stream(stream)
            self.pending = self.static._axon_verification or {}
            self.stable_kv = self.kv_outputs.copy()
            self.static._axon_verification = None
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self._record_outputs()
        self.graph.replay()
        self.static._axon_verification = self.pending
        return self.result

    def _record_outputs(self):
        # The fixed async allocator requires every tensor exposed outside the
        # capture to use preallocated storage. Keep all graph-local temporaries
        # inside this call so CUDA can capture both allocation and release.
        hidden, predictions, taps = self._forward()
        sources = [hidden]
        destinations = [self.result[0]]
        if predictions is not self.result[1]:
            sources.append(predictions)
            destinations.append(self.result[1])
        sources.extend(taps)
        destinations.extend(self.result[2])
        for idx, (_, transaction, _) in (self.static._axon_verification or {}).items():
            for src, dest in zip(transaction, self.pending[idx][1]):
                if src.data_ptr() != dest.data_ptr():
                    sources.append(src)
                    destinations.append(dest)
        for idx, kv in self.kv_outputs.items():
            sources.extend(kv)
            destinations.extend(self.stable_kv[idx])
        torch._foreach_copy_(destinations, sources)
        self.kv_outputs = self.stable_kv.copy()
        self.static._axon_verification = None

    def commit(self, cache, accepted_inputs):
        if self.active() is not cache:
            raise ValueError("the request does not own this verification")
        if self.recurrent:
            speculative_gdn.commit_block(self.static, accepted_inputs, mirror_cache=cache)
        if accepted_inputs:
            for idx in self.attention:
                k, v = self.kv_outputs[idx]
                cache.update(k[:, :, :accepted_inputs], v[:, :, :accepted_inputs], idx)
        self.cached_length = cache.get_seq_length()
