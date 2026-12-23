# Dependency and model boundaries

The portable planner uses the Python standard library. The graph extra
installs Torch, Transformers, ONNX, SafeTensors and NumPy separately.
The Python distribution contains no upstream model weights or NVIDIA
runtime libraries. Model repositories and dependencies retain their
own license terms. Review the terms of each checkpoint before distributing
a compiled copy. The verifier compares tensors without granting any
additional rights to redistribute them.

The independent MuxRT runtime and CUDA builder carry their own notices.
Hyperflare is a separately provisioned benchmark peer. It is not bundled.
The optional experimental GPU modules may import other packages, including
Triton, FlashInfer, TorchAO and FLA. These are outside the supported BF16
checkpoint preparation path.
