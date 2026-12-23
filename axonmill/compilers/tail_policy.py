"""Canonical schedules shared by offline screening and graph export."""

# One bit of choice for each of the two stages in each block kind.
_BLOCK = ("scalar", "matrix", "ffn-matrix", "mixer-matrix")
_PLANS = {mode: (mode, mode) for mode in _BLOCK}
_PLANS.update({"delta-matrix": ("matrix", "scalar"), "gqa-matrix": ("scalar", "matrix")})
for delta in _BLOCK:
    for gqa in _BLOCK:
        if (delta, gqa) not in _PLANS.values():
            _PLANS[f"delta={delta},gqa={gqa}"] = (delta, gqa)

PREFILL_TAILS = tuple(_PLANS)


def block_modes(policy):
    """Return a fresh mapping, keeping one screen identity per schedule."""
    delta, gqa = _PLANS[policy]
    return {"delta": delta, "gqa": gqa}
