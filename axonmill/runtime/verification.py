"""Reference checks for speculative candidates in offline experiments."""
from time import perf_counter


def greedy_commit(proposed, target_tokens, remaining, stop_ids=()):
    """Return emitted IDs and the number of accepted draft tokens.

    target_tokens[i] is the target prediction following the first i proposals.
    The last prediction supplies a bonus token when every proposal matches.
    A device-fused verifier can apply the same rule without transferring logits.
    """
    if len(target_tokens) != len(proposed) + 1 or remaining < 0:
        raise ValueError("greedy verification needs one extra target prediction and a nonnegative limit")
    if not remaining:
        return [], 0
    emitted = []
    for expected, token in zip(proposed, target_tokens):
        emitted.append(token)
        if token != expected:
            return emitted, len(emitted) - 1
        if len(emitted) == remaining or token in stop_ids:
            return emitted, len(emitted)
    emitted.append(target_tokens[-1])
    return emitted, len(proposed)


def decode_slice(advance, state, *, max_rounds, budget_ms=None, yield_requested=None):
    """Only combine plain, same-phase progress. Stop before a predicted budget overrun."""
    if max_rounds < 1:
        raise ValueError("at least one round required")
    start = perf_counter()
    deadline = None if budget_ms is None else start + budget_ms / 1000
    result = advance(state)
    phase = result.get("phase")
    if phase not in ("decode", "verify"):
        return result
    prior = 0
    for _ in range(1, max_rounds):
        if result.keys() != {"phase", "work"} or (yield_requested and yield_requested()):
            break
        if deadline is not None:
            now = perf_counter()
            if now + (now - start) >= deadline:
                break
            start = now
        work = result["work"]
        prior += work["count"]
        result = advance(state)
        if result.get("phase") != phase or result["work"]["unit"] != work["unit"]:
            raise ValueError("unexpected phase or work unit change during verification")
    if prior:
        work = result["work"]
        return dict(result, work=dict(work, count=prior + work["count"]))
    return result
