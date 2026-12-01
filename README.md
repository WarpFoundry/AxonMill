# AxonMill

AxonMill builds hardware-specific MuxRT model packages from Hugging Face architectures and safetensors checkpoints. Optimization happens offline. MuxRT executes the reference and every candidate. RSI-evaluator measures aligned prefill distributions and paired prefill/decode throughput.

The default fidelity policy compares each candidate against reference self-replay. Smaller KL is better. Promotion requires meeting the fidelity ceiling and improving both measured phases. Weights, architecture sources and generated operators belong to the exported package. Large artifacts live outside Git.
