"""Greedy DSpark selector for a static BF16 vanilla Markov projection on CUDA."""

import torch
import triton
import triton.language as tl


@triton.jit
def _score_tiles(Base, Previous, Embedding, Projection, Tags, BiasCache, Best, Index,
                 V: tl.constexpr, R: tl.constexpr, SLOTS: tl.constexpr, TILE: tl.constexpr):
    pid = tl.program_id(0)
    token = tl.load(Previous).to(tl.int32)
    slot = token % SLOTS
    rows = pid * TILE + tl.arange(0, TILE)
    live = rows < V
    bias_slot = BiasCache + slot * V + rows
    if tl.load(Tags + slot) == token:
        bias = tl.load(bias_slot, live, other=0)
    else:
        k = tl.arange(0, R)
        x = tl.load(Embedding + token * R + k).to(tl.float32)
        w = tl.load(Projection + rows[:, None] * R + k[None, :], live[:, None], other=0)
        bias = tl.sum(w.to(tl.float32) * x[None, :], axis=1).to(tl.bfloat16)
        tl.store(bias_slot, bias, live)
    raw = tl.load(Base + rows, live, other=0)
    # The trained head adds its rounded projection in the checkpoint dtype.
    scores = (raw.to(tl.float32) + bias.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    scores = tl.where(live, scores, -float("inf"))
    value = tl.max(scores, axis=0)
    winner = tl.min(tl.where(scores == value, rows, V), axis=0)
    tl.store(Best + pid, value)
    tl.store(Index + pid, winner)


@triton.jit
def _finish(Best, Index, Previous, Output, Tags, N: tl.constexpr, SLOTS: tl.constexpr, BLOCK: tl.constexpr):
    ids = tl.arange(0, BLOCK)
    scores = tl.load(Best + ids, ids < N, other=-float("inf"))
    indices = tl.load(Index + ids, ids < N, other=0x7fffffff)
    token = tl.load(Previous).to(tl.int32)
    winner = tl.min(tl.where(scores == tl.max(scores, axis=0), indices, 0x7fffffff), axis=0)
    tl.store(Output, winner)
    # Publish only after all tiles in the preceding launch have filled this slot.
    tl.store(Tags + token % SLOTS, token)


class CachedMarkov:
    def __init__(self, draft, slots=256):
        head = draft.markov_head
        if head is None or head.markov_head_type != "vanilla":
            raise ValueError("cached Markov selection requires a token-only vanilla head")
        self.embedding = head.markov_w1.weight
        self.projection = head.markov_w2.weight
        self.vocab, self.rank = self.projection.shape
        if (self.embedding.shape != self.projection.shape or self.rank != triton.next_power_of_2(self.rank)
                or self.projection.dtype != torch.bfloat16 or self.embedding.dtype != self.projection.dtype
                or not self.projection.is_contiguous() or not self.embedding.is_contiguous() or slots < 1):
            raise ValueError("unsupported Markov matrix layout")
        device = self.projection.device
        self.slots = slots
        self.tags = torch.full((slots,), -1, dtype=torch.int32, device=device)
        self.bias_cache = torch.empty((slots, self.vocab), dtype=torch.bfloat16, device=device)
        self.tile = 32
        self.blocks = triton.cdiv(self.vocab, self.tile)
        self.best = torch.empty(self.blocks, dtype=torch.float32, device=device)
        self.index = torch.empty(self.blocks, dtype=torch.int32, device=device)

    def __call__(self, base, previous, hidden):
        # The worker serializes decoder steps on one stream. The cache belongs to these weights.
        batch, width, vocab = base.shape
        if batch != 1 or vocab != self.vocab or base.stride(-1) != 1:
            raise ValueError("cached Markov selection requires contiguous vocabulary rows at batch one")
        tokens = torch.empty((1, width), dtype=torch.long, device=base.device)
        for pos in range(width):
            next_token = tokens[:, pos]
            _score_tiles[(self.blocks,)](base[:, pos], previous, self.embedding, self.projection,
                                         self.tags, self.bias_cache, self.best, self.index,
                                         vocab, self.rank, self.slots, self.tile)
            _finish[(1,)](self.best, self.index, previous, next_token, self.tags,
                          self.blocks, self.slots, triton.next_power_of_2(self.blocks))
            previous = next_token
        return tokens


def build(draft):
    return CachedMarkov(draft)
