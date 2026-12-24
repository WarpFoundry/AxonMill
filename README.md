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

We verified Torch Export and ONNX imports for Qwen3.5-0.8B, 2B and 4B with AxonMill 0.1.0 and MuxRT 0.2.0. The comparisons below measure BF16 text generation on one NVIDIA GPU. They include runtime behavior as well as the exported checkpoint.

## Runtime comparison

### Hyperflare vs MuxRT

**Qwen3.5 · RTX 5060 Ti (16 GiB) · 24 December 2026.** We compared MuxRT 0.2.0 with Hyperflare 0.7.8 using the same weights, tokenizer and input IDs. Both used BF16 weights and KV cache, a 1,024-token context and one greedy request at a time. Pruning, speculative decoding and prefix reuse were off.

Each model lists Hyperflare first, followed by MuxRT running AxonMill artifacts. With 512 input tokens, time to first token (TTFT) includes prefill and service overhead. Decode covers the next 15 tokens. Ranges span four round medians. Savings and gains use matched rounds. Accuracy covers 384 MMLU-Pro holdout questions.

| Model | Engine | TTFT (ms) ↓ | Saved (ms) | Decode (tok/s) ↑ | Gain | Accuracy ↑ |
|---|---|---:|---:|---:|---:|---:|
| 0.8B | Hyperflare | 16.83–17.25 | — | 238.9–239.4 | — | 27.9% |
| 0.8B | MuxRT | 16.19–16.52 | +0.59–0.85 | 261.9–262.5 | +9.5–9.8% | 29.2% |
| 2B | Hyperflare | 36.67–37.11 | — | 104.5 | — | 36.7% |
| 2B | MuxRT | 36.32–36.57 | +0.35–0.64 | 132.3–132.4 | +26.6–26.7% | 37.5% |
| 4B | Hyperflare | 84.74–85.57 | — | 48.0 | — | 52.1% |
| 4B | MuxRT | 82.99–84.99 | -0.19 … +1.97 | 54.4–54.6 | +13.5–13.8% | 52.3% |
| [4B retest](evidence/admission-4b/) | Hyperflare | 84.51–85.30 | — | 48.0 | — | 52.1% |
| [4B retest](evidence/admission-4b/) | MuxRT | 82.51–83.47 | +1.17–2.52 | 54.5–54.6 | +13.5–13.8% | 52.3% |

The first three pairs use MuxRT `5ea78f6a`. The 4B retest with MuxRT `73bcd188` and AxonMill `de6a135` passed 24/24 holdout latency checks. Both imports answered 201/384 correctly, including all 200 that Hyperflare got right. Both missed question 531, which the original BF16 model answered correctly. On development, MuxRT passed 24/24 latency checks and missed three previously correct answers, one against Hyperflare and two against the original model.

**Release checks remain open.** Across the three original runs, MuxRT passed 143/144 latency checks but missed two answers Hyperflare got right. Including the original BF16 model and MuxRT controls brings the total to nine distinct misses.

<details>
<summary>Installed MuxRT 73bcd188 · Device prefill and worker memory</summary>

| Model | 16 tokens (ms) | 128 tokens (ms) | 512 tokens (ms) | Sampled peak (MiB) |
|---|---:|---:|---:|---:|
| 0.8B | 4.24 | 5.44 | 15.03 | 1,520 |
| 2B | 9.69 | 11.32 | 35.26 | 5,552 |
| 4B | 23.00–23.01 | 27.73–27.75 | 81.93–82.00 | 13,170 |

[Six runs](https://github.com/WarpFoundry/MuxRT/tree/e2f3308f/replays/evidence/graph-checkpoint/hyperflare-bf16/device-73bcd188/) with AxonMill de6a135. Device times span Torch Export and ONNX medians and exclude service overhead. Memory was sampled every 10 ms in a separate pass and may miss short peaks.

</details>

<details>
<summary>5ea78f6a · Answer retention and timings for 16, 128 and 512 input tokens</summary>

Each column shows **development / holdout**. Each set contains 384 MMLU-Pro questions. The development set informed policy selection. The holdout excluded 2,944 previously used IDs. A loss counts a question MuxRT with AxonMill missed that a reference answered correctly in at least one run. The last column counts each question once across Hyperflare, the original BF16 model and MuxRT controls.

| Model | Hyperflare correct | MuxRT correct | Latency checks passed | Lost vs Hyperflare | Lost vs any reference |
|---|---:|---:|---:|---:|---:|
| 0.8B | 106 / 107 | 109 / 112 | 24/24 · 24/24 | 0 / 0 | 0 / 0 |
| 2B | 131–132 / 141 | 136 / 144 | 24/24 · 24/24 | 0 / 1 | 0 / 5 |
| 4B | 189 / 200 | 190 / 201 | 24/24 · 23/24 | 1 / 0 | 3 / 1 |

MuxRT missed question 11074 on the 2B holdout and 11095 on the 4B development set. Hyperflare changed its answer on 4832 when the order changed on 2B. The 4B holdout also missed one first-token target by 0.19 ms.

The original BF16 models scored 103, 133 and 189 on development, in order of increasing size. Both AxonMill imports retained all original correct answers on 0.8B and 2B. On 4B they lost 2479 and 11059. The table below covers the holdout, where 4B matched the original total but lost 531 and gained 7422.

| Model | Original BF16 | MuxRT direct | MuxRT with AxonMill | Original answers lost with AxonMill |
|---|---:|---:|---:|---:|
| 0.8B | 111 | 112 | 112 | 0 |
| 2B | 148 | 144 | 144 | 5 |
| 4B | 201 | 200 | 201 | 1 |

| Model | Input tokens | Hyperflare TTFT (ms) | MuxRT TTFT (ms) | Hyperflare next 15 (ms) | MuxRT next 15 (ms) |
|---|---:|---:|---:|---:|---:|
| 0.8B | 16 | 9.76–10.06 | 4.79–5.34 | 62.41–62.53 | 55.37–55.56 |
| 0.8B | 128 | 10.29–10.51 | 6.27–6.66 | 62.46–62.66 | 55.67–55.77 |
| 0.8B | 512 | 16.83–17.25 | 16.19–16.52 | 62.64–62.79 | 57.15–57.26 |
| 2B | 16 | 20.28–20.49 | 10.14–10.44 | 143.14–143.25 | 112.40–112.48 |
| 2B | 128 | 20.62–20.85 | 11.89–12.16 | 143.26–143.34 | 112.56–112.67 |
| 2B | 512 | 36.67–37.11 | 36.32–36.57 | 143.50–143.56 | 113.31–113.41 |
| 4B | 16 | 44.78–44.89 | 23.37–23.91 | 311.98–312.07 | 271.54–272.44 |
| 4B | 128 | 45.49–45.77 | 28.14–28.66 | 312.13–312.17 | 272.07–272.42 |
| 4B | 512 | 84.74–85.57 | 82.99–84.99 | 312.60–312.76 | 274.76–275.57 |

Each check compares median latency for one import (Torch Export or ONNX), round, input length and phase. Two rounds give 24 checks per model. Each median uses eight requests after two warmups. We computed gains within each matched round before rounding.

For 0.8B we alternated requests with optional MuxRT layer views disabled. Sampled peak memory was 1,658 MiB for Hyperflare and 1,520 MiB for MuxRT. For 2B and 4B we alternated entire processes on the same GPU with layer views enabled. AxonMill used graph rounding with the `matrix` and `mixer-matrix` prefill policies respectively. [Measurements and replay](https://github.com/WarpFoundry/MuxRT/tree/6b81fbae262cff00dbcd9e8440575918061710d4/replays/evidence/graph-checkpoint/hyperflare-bf16/fresh-panels-5ea78f6a/)

</details>

### vLLM and SGLang vs MuxRT · 22 December 2026

**External engine / MuxRT** in each pair. The [earlier decoder build](https://github.com/WarpFoundry/MuxRT/tree/6e8c981c5665dd13aacd144ef9d4e6942d72b6e8/replays/evidence/graph-checkpoint/decoder-runtime-suite/) used AxonMill 177379b, a 640-token context and one greedy request on the same RTX 5060 Ti. Both engines used BF16 weights and KV with pruning, speculation and prefix reuse off. Timings cover 512 input tokens and the next 15 tokens. Peak GPU memory was sampled. Losses count answers only the external engine got right.

| Model | External engine | TTFT (ms) ↓ | Decode (tok/s) ↑ | Peak MiB ↓ | Correct / 384 ↑ | Losses ↓ |
|---|---|---:|---:|---:|---:|---:|
| SmolLM2-135M-Instruct | vLLM 0.35.0 | 6.45 / 6.86 | 713.1 / 600.8 | 634 / 546 | 43 / 44 | 0 |
| SmolLM2-135M-Instruct | SGLang 1.0.0 | 7.25 / 6.93 | 765.4 / 600.7 | 1218 / 546 | 44 / 44 | 1 |
| Qwen3-0.6B | vLLM 0.35.0 | 16.91 / 18.63 | 275.9 / 251.5 | 1762 / 1474 | 87 / 86 | 2 |
| Qwen3-0.6B | SGLang 1.0.0 | 16.38 / 18.59 | 289.1 / 251.9 | 2358 / 1474 | 87 / 86 | 1 |

Across these four comparisons, MuxRT used 13.9–55.2% less peak GPU memory and decoded 8.9–21.5% more slowly. Only SmolLM2 against SGLang had a faster first token at this length. Neither model passed.

<details>
<summary>Earlier builds, default settings and policy experiments</summary>

On an RTX 5060 Ti, MuxRT returned identical token IDs and log probabilities for Torch Export, ONNX and direct loading across 848 responses per model and input path. The table counts correct answers on 384 development questions. “Lost” counts questions Hyperflare answered correctly and MuxRT missed.

| Qwen3.5 | MuxRT | Hyperflare 0.7.8 | Lost |
|---|---:|---:|---:|
| 0.8B | 109 | 106 | 0 |
| 2B | 131 | 130 | 2 |
| 4B | 185 | 188 | 3 |

A separate BF16 run measured one request at a time. **Decode throughput at 512 input tokens** (tokens/s, higher is better). These runs used optional layer views on 2B and 4B. The 0.8B run kept them off.

| Qwen3.5 | Hyperflare 0.7.8 | MuxRT | MuxRT gain |
|---|---:|---:|---:|
| 0.8B | 239.0–239.3 | 263.3–263.7 | +10.2% |
| 2B | 104.5–104.6 | 132.2–132.3 | +26.5% |
| 4B | 47.9 | 54.5 | +13.7% |

Both 0.8B and 2B used alternating requests with fresh Hyperflare processes for each graph import. Hyperflare log probabilities varied on one question per size with optional MuxRT layer views disabled. The 4B engines ran separately on the same GPU. Counting both current and earlier peer answers, MuxRT missed three distinct questions on 2B and four on 4B. See [MuxRT latency and memory results](https://github.com/WarpFoundry/MuxRT#local-benchmarks). These comparisons measure the two engines together with their loading paths. They cannot isolate the effect of export.

**The new 2B policy scored 136/384 and retained every correct answer from both Hyperflare runs and the MuxRT default.** The 4B policy scored 190/384 but missed one Hyperflare answer. Some Hyperflare log probabilities varied between passes, so release qualification remains open.

<details>
<summary>24 December review · Qwen3.5 prefill policies vs Hyperflare</summary>

The [24 December 2026 measurements](https://github.com/WarpFoundry/MuxRT/tree/8d30f59a/replays/evidence/graph-checkpoint/hyperflare-bf16/block-policies/) used the same RTX 5060 Ti, weights and inputs, BF16 weights and KV cache, and single-session greedy decoding. AxonMill fixed one policy per checkpoint for the same MuxRT worker. Hyperflare 0.7.8 timings came from a separate archived run on that GPU.

| Size | Engine and policy | First token (ms) | Next 15 (ms) | Correct / 384 | Misses (reference / all runs) | Latency checks passed |
|---|---|---:|---:|---:|---:|---:|
| 2B | Hyperflare | 36.61–37.12 | 143.48–143.54 | 130 | — | — |
| 2B | MuxRT · scalar | 36.88–36.89 | 113.47–113.52 | 131 | 2 / 3 | 11/12 |
| 2B | MuxRT · matrix | 36.07–36.78 | 113.31–113.32 | 130 | 2 / 4 | 11/12 |
| 2B | MuxRT · delta-matrix | 36.33–36.60 | 113.29–113.46 | 132 | 2 / 3 | 12/12 |
| 2B | MuxRT · gqa-matrix | 36.21–36.23 | 113.28–113.31 | 133 | 1 / 2 | 12/12 |
| 2B | MuxRT · ffn-matrix | 36.07–36.19 | 113.29–113.38 | 136 | 0 / 1 | 24/24 |
| 2B | MuxRT · matrix + graph | 36.10–36.88 | 113.28–113.37 | 136 | 0 / 0 | 24/24 |
| 4B | Hyperflare | 84.47–84.83 | 312.98–313.08 | 188 | — | — |
| 4B | MuxRT · scalar | 83.53–84.06 | 275.46–275.49 | 185 | 3 / 4 | 12/12 |
| 4B | MuxRT · matrix | 83.22–84.00 | 274.82–275.14 | 189 | 1 / 2 | 12/12 |
| 4B | MuxRT · delta-matrix | 83.02–83.91 | 274.75–275.47 | 188 | 2 / 3 | 12/12 |
| 4B | MuxRT · gqa-matrix | 83.05–83.27 | 274.80–276.58 | 188 | 2 / 3 | 12/12 |
| 4B | MuxRT · mixer-matrix | 83.16–83.96 | 274.75–275.05 | 189 | 1 / 1 | 24/24 |
| 4B | MuxRT · mixer-matrix + graph | 83.03–83.85 | 274.78–275.92 | 190 | 1 / 1 | 24/24 |

The [stage comparison](https://github.com/WarpFoundry/MuxRT/tree/main/replays/evidence/graph-checkpoint/hyperflare-bf16/stage-tails/) used matrix tails only in the feed-forward network on 2B and only in the attention and recurrent projections on 4B. Each stage-specific row combines 24 checks across Torch Export and ONNX against the same archived Hyperflare reference.

On 2B, graph rounding with matrix tails only in the feed-forward network reduced the score from 136 to 130. Using [matrix tails and graph rounding at every stage](https://github.com/WarpFoundry/MuxRT/tree/main/replays/evidence/graph-checkpoint/hyperflare-bf16/rounding-pairs/) restored the score to 136. Torch Export and ONNX gave identical outputs and each passed 12 latency checks.

Latency ranges cover two round medians at 512 input tokens, each with two warmups and eight measured requests. Each check requires matching or beating the reference for one length (16, 128 or 512), phase and round. The delta-matrix ranges include Torch Export and ONNX, each passing 12 checks. Misses count correct Hyperflare answers that MuxRT lost, first against the rebuilt reference, then across both reference builds combined. The 384 questions informed policy selection.

</details>

</details>

## License

Apache-2.0. Model weights and dependencies retain their own licenses.
