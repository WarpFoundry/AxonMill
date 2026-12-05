"""Capture-local BF16 candidate reduction for an XPress proposal graph."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pick(Base, Bias, Ids, Out, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    index = tl.arange(0, BLOCK)
    valid = index < N
    base = tl.load(Base + row * N + index, valid, other=0).to(tl.float32)
    bias = tl.load(Bias + row * N + index, valid, other=0).to(tl.float32)
    score = (base + bias).to(Base.dtype.element_ty).to(tl.float32)
    nan = valid & (score != score)
    best = tl.max(tl.where(valid & ~nan, score, -float("inf")), 0)
    first_nan = tl.min(tl.where(nan, index, N), 0)
    first_best = tl.min(tl.where(valid & (score == best), index, N), 0)
    winner = tl.where(first_nan < N, first_nan, first_best)
    tl.store(Out + row, tl.load(Ids + row * N + winner))


class GatheredChoice:
    def __init__(self, hidden, count):
        self.count = count
        shape = (hidden.shape[0], hidden.shape[1] - 1, count)
        self.base = hidden.new_empty(shape)
        self.ids = self.base.new_empty(shape, dtype=torch.long)
        self.bias = self.base.new_empty((*shape, 1))
        self.choice = self.ids.new_empty(shape[:-1])

    def top(self, logits):
        return torch.topk(logits, self.count, dim=-1, out=(self.base, self.ids))

    def step(self, readout, latent):
        torch.matmul(readout, latent.unsqueeze(-1), out=self.bias)
        _pick[(self.choice.numel(),)](self.base, self.bias, self.ids, self.choice,
                                      self.count, triton.next_power_of_2(self.count))
        return self.choice
