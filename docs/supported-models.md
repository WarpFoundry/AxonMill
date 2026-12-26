# Choosing an export path

The [single-checkpoint workflow](getting-started.md) covers BF16 text generation on these models.

| Original model | Torch Export and ONNX | Recorded evaluation |
|---|---|---|
| Qwen/Qwen3.5-0.8B | Both tested | [Runtime comparison](measurements.md) |
| Qwen/Qwen3.5-2B | Both tested | [Development and holdout](../evidence/alternating-panels/) |
| Qwen/Qwen3.5-4B | Both tested | [Installed retest](../evidence/admission-4b/) |

A successful export verifies plans and tensors. It does not guarantee identical generated answers.

For other models, first check the [native loading matrix](https://github.com/WarpFoundry/MuxRT/blob/main/docs/graph-runtime.md#supported-models).
A model with only direct loading coverage can run without AxonMill.
For an experimental graph, start with [decoder planning](decoder.md) and
test state reuse, tokenizer agreement and output equivalence before claiming
support. Quantized and non-text experiments remain outside this matrix.
