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

**Qwen3.5 · RTX 5060 Ti (16 GiB) · 24 December 2026.** We compared MuxRT 0.2.0 with Hyperflare 0.7.8 using the same weights, tokenizer and input IDs. Both used BF16 weights and KV cache, a 1,024-token context and one greedy request at a time. Pruning, speculative decoding and prefix reuse were off.

**512 input tokens.** Lower time to first token (TTFT) and higher decode throughput are better. TTFT includes prefill and service overhead. Throughput covers the next 15 tokens.

| Model | Hyperflare TTFT (ms) | MuxRT TTFT (ms) | Hyperflare tok/s | MuxRT tok/s | Decode gain | Checks across all lengths |
|---|---:|---:|---:|---:|---:|---:|
| 0.8B | 16.83–17.68 | 16.00–16.37 | 238.9–239.2 | 262.0–262.4 | +9.6–9.8% | 24/24 |
| 2B | 36.61–37.12 | 35.91–36.60 | 104.5 | 132.4 | +26.6–26.7% | 24/24 |
| 4B | 84.47–84.83 | 83.07–83.20 | 47.9 | 54.5–54.6 | +13.8–14.0% | 24/24 |

**Correct answers on 384 development questions.** A miss means Hyperflare answered correctly and MuxRT did not. We used these questions to select the prefill policies, so the scores cannot establish accuracy on unseen inputs.

| Model | Hyperflare | MuxRT | Misses |
|---|---:|---:|---:|
| 0.8B | 106 | 109 | 0 |
| 2B | 130 | 136 | 0 |
| 4B | 188 | 190 | 1 |

**Release checks remain open.** The 4B policy scored two more correct answers overall but missed question 11095. Hyperflare log probabilities also varied between passes at every size. The numbers compare complete engine configurations and include the effect of the selected policies.

On 0.8B the engines alternated requests with optional MuxRT layer views disabled. Sampled peak memory was 1,658 MiB for Hyperflare and 1,520 MiB for MuxRT. On 2B and 4B we compared new MuxRT runs with layer views enabled against archived Hyperflare runs on the same GPU. These used AxonMill graph rounding with the `matrix` and `mixer-matrix` prefill policies respectively. Small timing differences can vary across runs.

**Separate evaluation on 384 additional questions.** We froze the IDs before testing and excluded 2,944 IDs used in earlier panels. The source column uses the original BF16 model. A dash means that configuration was not measured on these questions.

| Model | Source | Hyperflare | MuxRT direct | MuxRT with AxonMill | Source answers lost after export |
|---|---:|---:|---:|---:|---:|
| 0.8B | 111 | 107 | — | 112 | 0 |
| 2B | 148 | — | 144 | 144 | 5 |
| 4B | 201 | — | 200 | 201 | 1 |

Both imports agreed. On 2B, direct loading also fell four answers short of the source. On 4B, both paths missed the same source answer. Only 0.8B had a fresh Hyperflare comparison on this panel. [Reproduce the comparison](https://github.com/WarpFoundry/MuxRT/tree/cec0baf19a3debb498b3d2740e3d530e0d301024/replays/evidence/graph-checkpoint/hyperflare-bf16/holdout-5ea78f6a/)

<details>
<summary>All input lengths and measurement method</summary>

| Model | Input tokens | Hyperflare TTFT (ms) | MuxRT TTFT (ms) | Hyperflare next 15 (ms) | MuxRT next 15 (ms) |
|---|---:|---:|---:|---:|---:|
| 0.8B | 16 | 9.72–10.01 | 4.80–5.17 | 62.40–62.45 | 55.38–55.45 |
| 0.8B | 128 | 9.99–10.34 | 6.12–6.70 | 62.52–62.84 | 55.74–55.83 |
| 0.8B | 512 | 16.83–17.68 | 16.00–16.37 | 62.72–62.80 | 57.17–57.24 |
| 2B | 16 | 20.19–20.35 | 10.20–10.25 | 143.20–143.27 | 112.33–112.45 |
| 2B | 128 | 20.43–20.82 | 11.80–12.11 | 143.33 | 112.55–112.62 |
| 2B | 512 | 36.61–37.12 | 35.91–36.60 | 143.48–143.54 | 113.29–113.33 |
| 4B | 16 | 44.62–44.84 | 23.36–23.42 | 312.33–312.34 | 271.47–271.77 |
| 4B | 128 | 45.36–45.41 | 28.16–28.22 | 312.39–312.59 | 271.96–272.33 |
| 4B | 512 | 84.47–84.83 | 83.07–83.20 | 312.98–313.08 | 274.68–275.14 |

Each latency check compares one median with Hyperflare. Two imports (Torch Export and ONNX), two rounds, three input lengths and two phases give 24 checks per model. Each median uses eight requests after two warmups. Ranges span the medians. We calculated throughput gains per round before rounding. [Captures and replay script](https://github.com/WarpFoundry/MuxRT/tree/b36659fc291497ab0d055d9a713dfb93b4298c12/replays/evidence/graph-checkpoint/hyperflare-bf16/installed-graphs-5ea78f6a/)

</details>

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
