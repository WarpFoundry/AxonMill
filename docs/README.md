# AxonMill documentation

AxonMill runs on the build machine. MuxRT runs on the inference device.
They exchange a checkpoint or a prepared deployment. The serving process
does not import this project.

## Prepare a model

| Goal | Guide |
|---|---|
| Install the CLI and prepare a supported checkpoint | [Quick start](../README.md#quick-start) |
| Choose a verified text model | [Supported checkpoints](../README.md#supported-checkpoints) |
| Compare Torch Export and ONNX and emit a single checkpoint | [Hybrid export](hybrid.md#one-deployable-checkpoint) |
| Build a decoder directory with a native worker | [Builder installation](../builders/README.md) |
| Load a prepared checkpoint on the device | [MuxRT runtime guide](https://github.com/WarpFoundry/MuxRT/blob/main/docs/graph-runtime.md) |

## Develop an optimizer

1. Start with [decoder planning](decoder.md) for commands, hardware budgets and qualification rules.
2. Read [prefix planning](prefix-plan.md) for graph contracts, incremental state and candidate measurements.
3. Choose a [strategy interface](strategies.md). For a custom operator, check the [shared registry](strategies.md#one-registry-for-torch-and-onnx) before adding a frontend.
4. Check [recorded results](https://github.com/WarpFoundry/AxonMill/blob/main/evidence/README.md) to distinguish a successful export from a measured improvement.

The [graph importer reference](../builders/graph/README.md) includes examples
from before the repository split. Start with the builder installation guide
for current paths.

## Experiments and historical records

These documents use separate environments and acceptance rules. They do
not extend the BF16 decoder support matrix.

| Area | Records |
|---|---|
| Prefix and operand diagnostics | [Replay commands](experiments.md) |
| Candidate screening | [Catalog](catalog.md), [strategy review](strategy-review.md) |
| Earlier GPU evaluation | [Workflow](workflow.md), [first qualification](first-qualification.md) |
| Kernel and precision studies | [Kernel strategies](kernel-strategies.md), [quantization](quantization.md) |
| Other architectures | [Denoising step](denoiser.md) |
