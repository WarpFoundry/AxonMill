# AxonMill

[![CI](https://github.com/WarpFoundry/AxonMill/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/WarpFoundry/AxonMill/actions/workflows/check.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Linux%20x86__64%20%7C%20Python%203.12-087f8c)

[WarpFoundry](https://github.com/WarpFoundry) · [Getting started](docs/getting-started.md) · [Architecture](docs/architecture.md) · [Models](docs/supported-models.md) · [Benchmarks](docs/benchmarks.md) · [Contributing](CONTRIBUTING.md)

AxonMill prepares models for on-device inference. It captures Torch Export
and ONNX graphs, checks their execution plans and writes a checkpoint that
[MuxRT](https://github.com/WarpFoundry/MuxRT) can run without Python.
You can extend offline planning with your own strategies without changing
the serving process.

[Documentation](docs/README.md) · [Supported checkpoints](#supported-checkpoints) · [Validation](https://github.com/WarpFoundry/AxonMill/blob/main/evidence/README.md) · [Changelog](CHANGELOG.md)

## Quick start

AxonMill 0.1.0 prepares BF16 text checkpoints offline for MuxRT 0.2.0.
Use Linux x86_64 and Python 3.12 on the build machine. The serving machine
only needs the native MuxRT runtime, a compatible NVIDIA driver and the
prepared model directory. Use trusted local weights and graphs.

From the repository root or unpacked source distribution, run

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install '.[graph]'
axonmill --version
axonmill hybrid-bundle "$HOME/models/Qwen3.5-0.8B" verified --capacity 1024 > build.json
```

For a local wheel, replace the installation command with `python -m pip install "./axonmill-0.1.0-py3-none-any.whl[graph]"`.
The base wheel without extras provides the portable planner. The graph extra
adds Torch, Transformers, ONNX and SafeTensors. Use a new output directory.
Allow disk space for two temporary weight copies. The report contains
the digests of both graphs and the generated checkpoint.

Copy the entire verified directory to the runtime machine. From the
extracted MuxRT runtime directory, run

```sh
bin/muxrt chat /path/to/verified "What is the capital of France?" 16
```

## Supported checkpoints

The verified path uses BF16 text generation on one NVIDIA GPU with
AxonMill 0.1.0 and MuxRT 0.2.0. Weights are obtained separately.

| Local model | Torch Export and ONNX | Verification |
|---|---|---|
| Qwen3.5-0.8B | Yes | [Joint qualification](https://github.com/WarpFoundry/AxonMill/tree/main/evidence/qualified-0.1.0/) |
| Qwen3.5-2B | Yes | [Additional direct and exported replay](https://github.com/WarpFoundry/MuxRT/tree/main/replays/evidence/graph-checkpoint/hyperflare-bf16/stage-replay) |
| Qwen3.5-4B | Yes | [Grouped recurrence](https://github.com/WarpFoundry/MuxRT/tree/main/replays/evidence/graph-checkpoint/grouped-recurrence) |

These checks cover the text component only. Successful export does not
establish performance parity. Only 0.8B passed the local paired Hyperflare
checks. See the [independent 2B and 4B results](https://github.com/WarpFoundry/MuxRT/tree/main/replays/evidence/graph-checkpoint/hyperflare-bf16/direct-2b-4b).

## Choose a workflow

- For a single deployment directory, use [hybrid export](docs/hybrid.md). Use `hybrid-export` and `hybrid-plan` when you need the graphs separately.
- For a custom forward or a new graph rewrite, start with [decoder planning](docs/decoder.md) and the [strategy interfaces](docs/strategies.md).
- For a native graph worker and its offline import tools, follow the [builder guide](builders/README.md).

## Development

Run the suites from the source root in a Python 3.12 environment. The graph extra supplies the frontend dependencies. The gpu-tests extra adds TorchAO for CUDA tests. Hardware-specific
checks can skip when their dependencies are unavailable.

```sh
python -m pip install '.[graph,gpu-tests]'
python -m unittest discover -s tests -t .
python -m unittest discover -s builders/graph -t .
```

See [third-party notices](THIRD-PARTY-NOTICES.md) for dependency licenses.
