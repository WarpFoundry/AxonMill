# AxonMill

AxonMill keeps a reusable catalog of quantization, pruning and kernel implementations and builds hardware-specific MuxRT model packages from Hugging Face architectures and safetensors checkpoints. Optimization happens offline. MuxRT executes the reference and every candidate. RSI-evaluator measures aligned prefill distributions and paired prefill/decode throughput.

Use the [catalog runner](docs/catalog.md) to run the same strategies on a new checkpoint or CUDA GPU and keep target-specific results.

The default fidelity ceiling is a sample-weighted mean KL of 0.005 against the base model (samples have equal weight). The default Blackwell search uses 96 fixed samples per candidate and 512 for independent confirmation, with separate ceilings on flat inputs and agent trajectories. Final release qualification uses the entire bank. Reference self-replay calibrates the measurement. P95 and maximum sample KL are reported. Promotion requires meeting the fidelity ceiling and improving both measured phases. Weights, architecture sources and generated operators belong to the exported package. Large artifacts live outside Git.

See the [workflow](docs/workflow.md) for setup and deployment and the [quantization policy](docs/quantization.md) for candidate selection and the fidelity budget.

The [kernel comparison](docs/kernel-strategies.md) defines matched Triton, TVM and cross-operator fusion experiments.
