"""Copy captured cache states to a new request in groups with the same layout."""

from collections import defaultdict

import torch
import triton
import triton.language as tl
from transformers.cache_utils import DynamicCache, DynamicLayer, LinearAttentionLayer


@triton.jit
def _gather(
    Pointers,
    Out,
    Elements: tl.constexpr,
    D1: tl.constexpr,
    D2: tl.constexpr,
    D3: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    Block: tl.constexpr,
):
    slot = tl.program_id(1)
    ptr = tl.load(Pointers + slot).to(tl.pointer_type(Out.dtype.element_ty))
    i = tl.program_id(0) * Block + tl.arange(0, Block)
    source = i // (D1 * D2 * D3) * S0 + i // (D2 * D3) % D1 * S1 + i // D3 % D2 * S2 + i % D3 * S3
    tl.store(Out + slot * Elements + i, tl.load(ptr + source, i < Elements, 0), i < Elements)


class Export:
    def __init__(self, cache, config):
        self.config = config
        self.groups = []
        members = defaultdict(list)
        for layer_id, layer in enumerate(cache.layers):
            if type(layer) is LinearAttentionLayer:
                names = ("conv_states", "recurrent_states")
            elif type(layer) is DynamicLayer:
                names = ("keys", "values")
            else:
                raise ValueError(f"unsupported cache layer {type(layer).__name__}")
            for name in names:
                tensor = getattr(layer, name)
                members[(tensor.dtype, tensor.shape, tensor.stride())].append((layer_id, name, tensor))
        for (_, shape, stride), states in members.items():
            target = states[0][-1]
            pointers = torch.tensor([t.data_ptr() for _, _, t in states], device=target.device)
            size = (1,) * (4 - len(shape)) + tuple(shape)
            strides = (0,) * (4 - len(stride)) + stride
            self.groups.append((states, target, pointers, size, strides))

    def copy(self):
        owned = DynamicCache(config=self.config)
        for states, src, pointers, size, strides in self.groups:
            out = src.new_empty((len(states), *src.shape))
            count = src.numel()
            _gather[(triton.cdiv(count, 512), len(states))](pointers, out, count, *size[1:], *strides, 512)
            for (i, name, _), view in zip(states, out.unbind(0), strict=True):
                layer = owned.layers[i]
                setattr(layer, name, view)
                layer.device, layer.dtype = view.device, view.dtype
                if name == "conv_states":
                    layer.max_batch_size, layer.conv_kernel_size = view.size(0), view.size(-1)
                    layer.is_conv_states_initialized = layer.has_previous_state = True
                elif name == "recurrent_states":
                    layer.is_recurrent_states_initialized = True
                else:
                    layer.is_initialized = True
        return owned
