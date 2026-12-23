"""Canonical schedules shared by offline screening and graph export."""

# One bit of choice for each of the two stages in each block kind.
BLOCK_TAILS = ("scalar", "matrix", "ffn-matrix", "mixer-matrix")
_PLANS = {mode: (mode, mode) for mode in BLOCK_TAILS}
_PLANS.update({"delta-matrix": ("matrix", "scalar"), "gqa-matrix": ("scalar", "matrix")})
for delta in BLOCK_TAILS:
    for gqa in BLOCK_TAILS:
        if (delta, gqa) not in _PLANS.values():
            _PLANS[f"delta={delta},gqa={gqa}"] = (delta, gqa)

PREFILL_TAILS = tuple(_PLANS)


def block_modes(policy):
    """Return a fresh mapping, keeping one screen identity per schedule."""
    delta, gqa = _PLANS[policy]
    return {"delta": delta, "gqa": gqa}
