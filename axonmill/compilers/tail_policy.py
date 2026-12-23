"""Projection policies available to both offline measurement and graph export."""
STAGE_TAILS = ("ffn-matrix", "mixer-matrix")
PREFILL_TAILS = ("scalar", "matrix", "delta-matrix", "gqa-matrix", *STAGE_TAILS)
