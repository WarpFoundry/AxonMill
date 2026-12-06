"""Greedy DSpark selector for a static BF16 vanilla Markov projection on CUDA."""

import torch
import triton
import triton.language as tl


@triton.jit
def _choose_slot(token, Tags, Next, SLOTS: tl.constexpr):
    first = token % (SLOTS // 2)
    second = first + SLOTS // 2
    first_tag = tl.load(Tags + first)
    second_tag = tl.load(Tags + second)
    victim = tl.where(tl.load(Next + first) == 0, first, second)
    return tl.where(first_tag == token, first, tl.where(second_tag == token, second, victim))


@triton.jit
def _score_tiles(Base, Previous, Embedding, Projection, Tags, Next, BiasCache, Best, Index,
                 V: tl.constexpr, R: tl.constexpr, SLOTS: tl.constexpr, TILE: tl.constexpr,
                 TWO: tl.constexpr = False, PAIR: tl.constexpr = False):
    pid = tl.program_id(0)
    token = tl.load(Previous).to(tl.int32)
    slot = _choose_slot(token, Tags, Next, SLOTS) if PAIR else token % SLOTS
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
    if TWO:
        rest = tl.where(rows != winner, scores, -float("inf"))
        second = tl.max(rest, axis=0)
        runner_up = tl.min(tl.where((rest == second) & (rows != winner) & live, rows, V), axis=0)
        offset = tl.num_programs(0) + pid
        tl.store(Best + offset, second)
        tl.store(Index + offset, runner_up)


@triton.jit
def _finish(Best, Index, Previous, Output, Tags, Next, N: tl.constexpr, SLOTS: tl.constexpr, BLOCK: tl.constexpr,
            SECOND_OFFSET: tl.constexpr = 0, PAIR: tl.constexpr = False):
    ids = tl.arange(0, BLOCK)
    scores = tl.load(Best + ids, ids < N, other=-float("inf"))
    indices = tl.load(Index + ids, ids < N, other=0x7fffffff)
    token = tl.load(Previous).to(tl.int32)
    winner = tl.min(tl.where(scores == tl.max(scores, axis=0), indices, 0x7fffffff), axis=0)
    tl.store(Output, winner)
    if SECOND_OFFSET:
        local_second = tl.load(Best + N + ids, ids < N, other=-float("inf"))
        local_second_id = tl.load(Index + N + ids, ids < N, other=0x7fffffff)
        other_scores = tl.where(indices == winner, local_second, scores)
        other_ids = tl.where(indices == winner, local_second_id, indices)
        second = tl.min(tl.where(other_scores == tl.max(other_scores, axis=0), other_ids, 0x7fffffff), axis=0)
        tl.store(Output + SECOND_OFFSET, second)
    # Publish only after all tiles in the preceding launch have filled this slot.
    if PAIR:
        slot = _choose_slot(token, Tags, Next, SLOTS)
        tl.store(Next + token % (SLOTS // 2), (slot < SLOTS // 2).to(tl.int32))
        tl.store(Tags + slot, token)
    else:
        tl.store(Tags + token % SLOTS, token)


class CachedMarkov:
    def __init__(self, draft, slots=256, *, tile=32, two_way=False):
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
        if two_way and (slots < 2 or slots % 2):
            raise ValueError("two-way ranking needs an even number of cache slots")
        self.two_way = two_way
        self.tags = torch.full((slots,), -1, dtype=torch.int32, device=device)
        self.next_way = (torch.zeros(slots // 2, device=device, dtype=torch.int32)
                         if two_way else self.tags)
        self.bias_cache = torch.empty((slots, self.vocab), dtype=torch.bfloat16, device=device)
        if tile not in (32, 128):
            raise ValueError("expected a 32- or 128-row Markov score tile")
        self.tile = tile
        self.blocks = triton.cdiv(self.vocab, self.tile)
        self.best = torch.empty(self.blocks * 2, dtype=torch.float32, device=device)
        self.index = torch.empty(self.blocks * 2, dtype=torch.int32, device=device)

    def __call__(self, base, previous, hidden):
        return self._select(base, previous, False)

    def top_two(self, base, previous):
        """Return the main branch and a sibling at each position, given that main prefix."""
        if self.vocab < 2:
            raise ValueError("two distinct choices require at least two tokens")
        return self._select(base, previous, True)

    def top_two_into(self, base, previous, tokens):
        if (tokens.shape != (2, base.shape[1]) or tokens.dtype != torch.long
                or tokens.device != base.device or not tokens.is_contiguous()):
            raise ValueError("expected two contiguous output rows of device token IDs")
        return self._select(base, previous, True, tokens)

    def _select(self, base, previous, two, tokens=None):
        # The worker serializes decoder steps on one stream. The cache belongs to these weights.
        batch, width, vocab = base.shape
        if batch != 1 or vocab != self.vocab or base.stride(-1) != 1:
            raise ValueError("cached Markov selection requires contiguous vocabulary rows at batch one")
        if tokens is None:
            tokens = torch.empty((2 if two else 1, width), dtype=torch.long, device=base.device)
        for pos in range(width):
            next_token = tokens[:1, pos]
            _score_tiles[(self.blocks,)](base[:, pos], previous, self.embedding, self.projection,
                                         self.tags, self.next_way, self.bias_cache, self.best, self.index,
                                         vocab, self.rank, self.slots, self.tile, TWO=two, PAIR=self.two_way)
            _finish[(1,)](self.best, self.index, previous, next_token, self.tags, self.next_way,
                          self.blocks, self.slots, triton.next_power_of_2(self.blocks), SECOND_OFFSET=width if two else 0, PAIR=self.two_way)
            previous = next_token
        return tokens


def build(draft):
    return CachedMarkov(draft)


def build_wide(draft):
    """Use fewer score tiles for a release qualified with a large vocabulary."""
    return CachedMarkov(draft, tile=128)


def build_associative(draft):
    """Keep two recently selected token biases per set at the same vocabulary storage size."""
    return CachedMarkov(draft, tile=128, two_way=True)
