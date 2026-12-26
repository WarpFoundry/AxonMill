# AxonMill

**English** · [简体中文](README.zh-CN.md)

[![CI](https://github.com/WarpFoundry/AxonMill/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/WarpFoundry/AxonMill/actions/workflows/check.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Linux%20x86__64%20%7C%20Python%203.12-087f8c)

**Turn a local model into a checkpoint you can verify before deployment.** AxonMill exports the same BF16 decoder through Torch Export and ONNX, compares the execution plans and tensor bytes, then writes one checkpoint for MuxRT. Python stays on the build machine.

![Torch Export and ONNX plans and tensors are compared before writing one checkpoint for MuxRT.](docs/pipeline.svg)

[Documentation](docs/README.md) · [Measurements](docs/measurements.md) · [MuxRT](https://github.com/WarpFoundry/MuxRT)

> **Developer preview** · The BF16 text path is available from source. Per-question accuracy checks remain open.

## Quick start

Use Python 3.12 on Linux x86_64. From the repository root, point the command at a trusted local checkpoint and choose a new output directory.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install '.[graph]'
axonmill hybrid-bundle "$HOME/models/Qwen3.5-0.8B" verified --capacity 1024 > build.json
```

After a successful build, keep `build.json` for its digests. Copy `verified/` to the device and run this from the MuxRT runtime directory.

```sh
bin/muxrt chat /path/to/verified "What is the capital of France?" 16
```

## Supported checkpoints

**Qwen3.5-0.8B, 2B and 4B** · BF16 text generation. We verified both graph frontends on all three sizes. [Export options](docs/hybrid.md) include paired outputs for testing each frontend independently.

## Runtime comparison

**Hyperflare 0.7.8 → MuxRT 0.2.0 with AxonMill checkpoints** · RTX 5060 Ti 16 GiB, 512 input tokens, BF16 weights and KV cache. We used a local Hyperflare recipe to match KV precision. Both engines used the same weights and input IDs, one greedy request at a time, with pruning, speculation and prefix reuse off.

| Qwen3.5 | First token (ms) ↓ | Decode (tok/s) ↑ | Decode gain | Accuracy ↑ |
|---|---:|---:|---:|---:|
| 0.8B | 16.83–17.25 → 16.19–16.52 | 238.9–239.4 → 261.9–262.5 | **+9.5–9.8%** | 27.9% → 29.2% |
| 2B | 36.67–37.11 → 36.32–36.57 | 104.5 → 132.3–132.4 | **+26.6–26.7%** | 36.7% → 37.5% |
| 4B | 84.51–85.30 → 82.51–83.47 | 48.0 → 54.5–54.6 | **+13.5–13.8%** | 52.1% → 52.3% |

Ranges cover four round medians. Decode covers the next 15 tokens. Accuracy uses 384 MMLU-Pro holdout questions. The 0.8B and 2B runs used MuxRT `5ea78f6a`. The 4B retest used `73bcd188`. Total scores rose, but 2B and 4B still missed answers the references got right. Hyperflare scores also varied between runs.

These numbers measure the full runtime and checkpoint together. They do not isolate the effect of graph compilation.

## Get involved

Trying a new graph? Share the model revision, export settings and first operation that failed. See the [contribution guide](docs/development.md#contributing). Star this repository to bookmark it, or use **Watch → Custom → Releases** for version updates.

## License

Apache-2.0. Model weights and dependencies retain their own licenses.
