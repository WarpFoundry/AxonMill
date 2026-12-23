# AxonMill

**English** · [简体中文](README.zh-CN.md)

[![CI](https://github.com/WarpFoundry/AxonMill/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/WarpFoundry/AxonMill/actions/workflows/check.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Linux%20x86__64%20%7C%20Python%203.12-087f8c)

[Documentation](docs/README.md) · [Benchmarks](docs/benchmarks.md) · [Contributing](docs/development.md#contributing)

AxonMill is an extensible offline graph compiler and optimizer for on-device inference. It checks Torch Export and ONNX plans against the same weights and prepares one checkpoint for [MuxRT](https://github.com/WarpFoundry/MuxRT).

- Compare graph representations and verify tensors before deployment.
- Add planning strategies or custom operators without changing the runtime.
- Keep Python and graph dependencies on the build machine.

## Quick start

On Linux x86_64 with Python 3.12, run these commands from the source root. Use trusted local weights, a new output directory and space for two temporary weight copies.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install '.[graph]'
axonmill hybrid-bundle "$HOME/models/Qwen3.5-0.8B" verified --capacity 1024 > build.json
```

Keep `build.json` for the graph and checkpoint digests. Copy the entire `verified` directory to the device. From the extracted MuxRT runtime directory, run

```sh
bin/muxrt chat /path/to/verified "What is the capital of France?" 16
```

## Supported checkpoints

AxonMill 0.1.0 and MuxRT 0.2.0 support BF16 text generation on one NVIDIA GPU.

| Qwen3.5 | Torch Export and ONNX | Verification |
|---|---|---|
| 0.8B | Yes | Joint compiler and runtime checks |
| 2B | Yes | Direct and exported outputs matched |
| 4B | Yes | Grouped recurrent heads tested |

Only 0.8B passed the paired local Hyperflare comparison. Separate direct runs on 2B and 4B missed answer retention and latency targets. These runs do not measure the speedup from export.

## License

Apache-2.0. Model weights and dependencies retain their own licenses.
