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

### Runtime comparison

On an RTX 5060 Ti, MuxRT returned identical token IDs and log probabilities for Torch Export, ONNX and direct loading across 848 responses per model and input path. The table counts correct answers on 384 development questions. “Lost” counts questions Hyperflare answered correctly and MuxRT missed.

| Qwen3.5 | MuxRT | Hyperflare 0.7.8 | Lost |
|---|---:|---:|---:|
| 0.8B | 109 | 106 | 0 |
| 2B | 131 | 130 | 2 |
| 4B | 185 | 188 | 3 |

Both 0.8B and 2B used alternating requests with fresh Hyperflare processes for each graph import. Hyperflare log probabilities varied on one question per size with optional MuxRT layer views disabled. The 4B engines ran separately on the same GPU. Counting both current and earlier peer answers, MuxRT missed three distinct questions on 2B and four on 4B. See [MuxRT latency and memory results](https://github.com/WarpFoundry/MuxRT#local-benchmarks). These comparisons measure the two engines together with their loading paths. They cannot isolate the effect of export.

## License

Apache-2.0. Model weights and dependencies retain their own licenses.
