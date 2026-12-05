"""Project dense BF16 verifier rows and select the first maximum in each vocabulary row."""

import torch
import triton
import triton.language as tl


@triton.jit
def _winner(values, indices, valid, size: tl.constexpr):
    nan = valid & (values != values)
    best = tl.max(tl.where(nan, -float("inf"), values), 0)
    first_best = tl.min(tl.where(valid & (values == best), indices, size), 0)
    first_nan = tl.min(tl.where(nan, indices, size), 0)
    return tl.where(first_nan < size, first_nan, first_best), tl.where(first_nan < size, float("nan"), best)


@triton.jit
def _tile_winners(scores, indices, values, size: tl.constexpr, tiles: tl.constexpr, block: tl.constexpr):
    tile, row = tl.program_id(0), tl.program_id(1)
    offsets = tile * block + tl.arange(0, block)
    valid = offsets < size
    scores_in = tl.load(scores + row * size + offsets, valid, other=-float("inf")).to(tl.float32)
    index, value = _winner(scores_in, offsets, valid, size)
    tl.store(indices + row * tiles + tile, index)
    tl.store(values + row * tiles + tile, value)


@triton.jit
def _row_winners(indices, values, output, size: tl.constexpr, tiles: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    offsets = tl.arange(0, block)
    valid = offsets < tiles
    scores = tl.load(values + row * tiles + offsets, valid, other=-float("inf"))
    candidates = tl.load(indices + row * tiles + offsets, valid, other=size)
    index, _ = _winner(scores, candidates, valid, size)
    tl.store(output + row, index)


def bind(head):
    """Return a workspace factory for one inference graph width at a time."""
    if (type(head) is not torch.nn.Linear or head.bias is not None or head.training
            or type(head.weight) is not torch.nn.Parameter or head.weight.device.type != "cuda"
            or head.weight.dtype != torch.bfloat16 or head.weight.layout != torch.strided
            or "forward" in vars(head) or head._forward_hooks or head._forward_pre_hooks):
        raise ValueError("the graph prediction stage requires an unmodified, bias-free CUDA BF16 linear head")
    weight = head.weight
    vocab, hidden_dim = weight.shape
    block = 1024
    tiles = triton.cdiv(vocab, block)

    def prepare(width):
        # The CUDA async allocator requires Triton launch arguments to exist before capture.
        scores = weight.new_empty((width, vocab))
        indices = scores.new_empty((width, tiles), dtype=torch.int32)
        values = scores.new_empty((width, tiles), dtype=torch.float32)
        result = scores.new_empty((1, width), dtype=torch.long)

        def predict(hidden):
            torch.mm(hidden.view(width, hidden_dim), weight.T, out=scores)
            _tile_winners[(tiles, width)](scores, indices, values, vocab, tiles, block)
            _row_winners[(width,)](indices, values, result, vocab, tiles, triton.next_power_of_2(tiles))
            return result

        return predict

    return prepare
