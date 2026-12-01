"""Run genuine left-padded prefill through packed grouped-query FlashAttention."""

from functools import wraps
from types import FunctionType, MethodType

import torch
from torch.nn import functional as F


def left_padding(mask):
    lengths = []
    indices = []
    for lane, row in enumerate(mask.tolist()):
        length = sum(row)
        if not isinstance(length, int) or not 0 < length <= len(row):
            return None
        pad = len(row) - length
        if any(row[:pad]) or not all(value == 1 for value in row[pad:]):
            return None
        lengths.append(length)
        indices.extend(range(lane * len(row) + pad, (lane + 1) * len(row)))
    if min(lengths) == mask.size(1):
        return mask.shape, None, None, max(lengths)
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    return (mask.shape, torch.tensor(indices, device=mask.device),
            torch.tensor(cu, dtype=torch.int32, device=mask.device), max(lengths))


def attend(layout, q, k, v, scaling):
    (batch, width), indices, offsets, longest = layout
    if indices is None:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scaling,
                                               enable_gqa=q.size(1) != k.size(1)).transpose(1, 2)
    def pack(t):
        rows = t.transpose(1, 2).reshape(batch * width, t.size(1), t.size(-1))
        return rows.index_select(0, indices)

    packed, *_ = torch.ops.aten._flash_attention_forward.default(
        pack(q), pack(k), pack(v), offsets, offsets, longest, longest, 0.0, True,
        False, scale=scaling,
    )
    output = packed.new_zeros(batch * width, q.size(1), q.size(-1))
    output.index_copy_(0, indices, packed)
    return output.view(batch, width, q.size(1), q.size(-1))


def bind(model, root, stage):
    layout = None
    split_decode = stage.get("decode_attention", False)
    if split_decode:
        from .split_decode import attend_one
    original = model.forward

    @wraps(original)
    def forward(*args, **kwargs):
        nonlocal layout
        mask = kwargs.get("attention_mask")
        ids = kwargs.get("input_ids")
        previous = layout
        try:
            layout = None
            if (not args and ids is not None and mask is not None and mask.ndim == 2
                    and mask.shape == ids.shape and ids.size(0) > 1 and ids.size(1) > 1
                    and kwargs.get("past_key_values") is None and not kwargs.get("output_attentions")):
                layout = left_padding(mask)
            return original(*args, **kwargs)
        finally:
            layout = previous

    class Interface:
        def __init__(self, registry):
            self.registry = registry

        def get_interface(self, name, eager):
            stock = self.registry.get_interface(name, eager)
            if (layout is None and not split_decode) or name != "sdpa":
                return stock

            def run(layer, q, k, v, mask, dropout=0.0, scaling=None, **kwargs):
                if (split_decode and not dropout and layer.is_causal and q.dtype == torch.bfloat16
                        and q.size(2) == 1 and not kwargs.get("is_causal", False)):
                    result = attend_one(q, k, v, mask, scaling if scaling is not None else q.size(-1) ** -0.5)
                    if result is not None:
                        return result, None
                if (layout is None or dropout or not layer.is_causal or q.dtype != torch.bfloat16
                        or q.size(2) != k.size(2) or q.size(-1) > 256):
                    return stock(layer, q, k, v, mask, dropout=dropout, scaling=scaling, **kwargs)
                return attend(layout, q, k, v, scaling), None
            return run

    count = 0
    for layer in model.modules():
        if type(layer).__name__ not in stage["classes"]:
            continue
        fn = type(layer).forward
        scope = dict(fn.__globals__)
        scope["ALL_ATTENTION_FUNCTIONS"] = Interface(scope["ALL_ATTENTION_FUNCTIONS"])
        method = FunctionType(fn.__code__, scope, fn.__name__, fn.__defaults__, fn.__closure__)
        method.__kwdefaults__ = fn.__kwdefaults__
        layer.forward = MethodType(method, layer)
        count += 1
    if not count:
        raise ValueError("no matching causal attention modules")
    if stage.get("packed_prefill", True):
        model.forward = forward
    return dict(operator="packed-causal-prefill", bound_layers=count)
