# Choosing an export path

The [checkpoint table](../README.md#supported-checkpoints) identifies the
exact tested variants and links to the evidence for each. For those entries,
use the BF16 text path with both graph frontends.

For other models, first check the [native loading matrix](https://github.com/WarpFoundry/MuxRT/blob/main/docs/graph-runtime.md#supported-models).
A model with only direct loading coverage can run without AxonMill.
For an experimental graph, start with [decoder planning](decoder.md) and
test state reuse, tokenizer agreement and output equivalence before claiming
support. Quantized and non-text experiments remain outside this matrix.
