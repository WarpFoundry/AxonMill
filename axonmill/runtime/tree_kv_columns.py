"""Move a verified physical KV column across a resident homogeneous attention bank."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["destination", "source"],
            do_not_specialize_on_alignment=["destination", "source"])
def _copy_column(Pointers, Example, destination, source, HEAD_STRIDE: tl.constexpr,
                 ROW_STRIDE: tl.constexpr, DIM: tl.constexpr, TILE: tl.constexpr):
    bank = tl.program_id(0)
    head = tl.program_id(1)
    pointer = tl.load(Pointers + bank).to(Example.dtype)
    lane = tl.arange(0, TILE)
    base = pointer + head * HEAD_STRIDE + lane
    value = tl.load(base + source * ROW_STRIDE, mask=lane < DIM, other=0)
    tl.store(base + destination * ROW_STRIDE, value, mask=lane < DIM)


class ColumnBank:
    def __init__(self, tensors):
        # Keep the allocations referenced by the device pointer table alive.
        self.storage = tensors
        first = tensors[0]
        self.pointers = torch.tensor([t.data_ptr() for t in tensors],
                                     dtype=torch.int64, device=first.device)

    @classmethod
    def from_layers(cls, layers):
        tensors = tuple(t for layer in layers for t in (layer.keys, layer.values))
        first = tensors[0]
        if (not first.is_cuda or first.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                or first.ndim != 4 or first.shape[0] != 1 or first.stride(3) != 1):
            return None
        if any((t.shape, t.stride(), t.dtype, t.device) !=
               (first.shape, first.stride(), first.dtype, first.device) for t in tensors):
            return None
        columns = cls(tensors)
        # Compile the same kernel used by every accepted path while the graph is being prepared.
        columns.copy(0, 0)
        return columns

    def copy(self, destination, source):
        first = self.storage[0]
        _copy_column[(len(self.storage), first.shape[1])](
            self.pointers, first, destination, source, first.stride(1), first.stride(2),
            first.shape[3], triton.next_power_of_2(first.shape[3]))
