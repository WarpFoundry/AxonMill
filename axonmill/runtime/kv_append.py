"""Reserve contiguous K/V backing storage in token blocks for each dynamic request cache."""

from functools import wraps
from types import MethodType

from transformers.cache_utils import DynamicLayer


def grow(layer, keys, values, *args, **kwargs):
    if not layer.is_initialized:
        layer.lazy_initialization(keys, values)
    previous = layer.get_seq_length()
    for old, new in ((layer.keys, keys), (layer.values, values)):
        if (new.ndim != 4 or new.shape[:3] != keys.shape[:3] or
                (previous and (new.shape[:2] != old.shape[:2] or new.size(-1) != old.size(-1)
                               or new.dtype != old.dtype or new.device != old.device))):
            return DynamicLayer.update(layer, keys, values, *args, **kwargs)
    length = previous + keys.size(-2)
    marker = getattr(layer, "_axon_kv_views", None)
    original = (id(layer.keys), id(layer.values), layer.keys.data_ptr(), layer.values.data_ptr())
    reuse = marker is not None and marker[:4] == original and length <= marker[4]
    block = layer._axon_kv_block
    capacity = marker[4] if reuse else ((length + block - 1) // block) * block

    def append(old, incoming):
        b, h, steps, d = incoming.shape
        if reuse:
            view = old.as_strided((b, h, length, d), old.stride())
        else:
            view = incoming.new_empty((b, h, capacity, d))[:, :, :length]
            if previous:
                view[:, :, :previous].copy_(old)
        view[:, :, previous:].copy_(incoming)
        return view

    layer.keys, layer.values = append(layer.keys, keys), append(layer.values, values)
    layer._axon_kv_views = (id(layer.keys), id(layer.values), layer.keys.data_ptr(),
                            layer.values.data_ptr(), capacity)
    return layer.keys, layer.values


def install(layer, tokens):
    if type(layer) is DynamicLayer and "update" not in vars(layer):
        layer._axon_kv_block = tokens
        layer.update = MethodType(grow, layer)


def bind(model, root, stage):
    block = stage["block_tokens"]
    def wrap(layer):
        original = layer.forward
        @wraps(original)
        def forward(*args, **kwargs):
            cache = kwargs.get("past_key_values")
            if cache is not None and layer.layer_idx < len(cache.layers):
                install(cache.layers[layer.layer_idx], block)
            return original(*args, **kwargs)
        return forward

    count = 0
    for layer in model.modules():
        if type(layer).__name__ in stage["classes"]:
            layer.forward = wrap(layer)
            count += 1
    if not count:
        raise ValueError("no matching full-attention call sites for the dynamic KV cache")
    return dict(operator="block-reserved-kv", layers=count, block_tokens=block)
