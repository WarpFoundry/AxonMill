# Prompt lookup on edge GPUs

These measurements compare the stock Transformers 5.15.0 prompt lookup generator with the MuxRT service. Each model supplies its own tokenizer, chat template and BF16 target. Both arms use SDPA, greedy decoding, four proposed tokens, a maximum matching n-gram of two and a single request in flight. The MuxRT decoder indexes committed tokens on the host and verifies each proposal in the resident model worker. Prefix state is private to each request. No auxiliary checkpoint is needed.

The short panel contains the same [16 message histories](../mtp/qwen35-4b/confirmation-messages.jsonl) in English and Chinese across MMLU-Pro, MBPP, CMRC2018 and CrossWOZ. Each model renders these messages once before both arms run. Each implementation warms every prompt, then completes three passes with a fixed 64-token budget. The [long panel](long-messages.jsonl) has 32 additional prompt IDs, eight per source. Each arm warms four prompts and completes two passes at 256 tokens. Both protocols time prefill and decoding through final token delivery. Data loading, tokenization and service startup occur outside timing.

The comparison reports total output tokens divided by total elapsed time. It also reports token agreement with the independent upstream generator and ordinary decoding. The 95% interval resamples whole paired prompt IDs with all their repetitions. This describes sensitivity to the chosen prompts. It does not measure cross-machine variation or accuracy on the source benchmarks. For the separate EOS column each transcript is cut at its first model stop token; the measured latencies still cover the fixed output budget. Generated tokens exceeding an upstream length cap, if present, are counted in a separate raw-token throughput.

| Checkpoint | Publisher revision | BF16 target |
| --- | --- | --- |
| Qwen3-4B | [1cfa9a72](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c) | Qwen3 |
| SmolLM2-1.7B-Instruct | [31b70e2e](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/tree/31b70e2e869a7173562077fd711b654946d38674) | Llama |
| SmolLM2-135M-Instruct | [12fd25f7](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) | Llama |

## Measured throughput

| Target | Generated tokens | Unique prompts × passes | Official tok/s | MuxRT tok/s | Throughput ratio (paired prompt 95% interval) | Full token agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen3-4B](Qwen3-4B/comparison.json) | 64 | 16 × 3 | 50.20 | 52.32 | 1.042 (1.040–1.044) | 16/16 |
| [Qwen3-4B](Qwen3-4B/long/comparison.json) | 256 | 32 × 2 | 55.61 | 58.56 | 1.053 (1.052–1.054) | 32/32 |
| [SmolLM2-1.7B-Instruct](SmolLM2-1.7B-Instruct/comparison.json) | 64 | 16 × 3 | 119.30 | 128.78 | 1.079 (1.074–1.085) | 16/16 |
| [SmolLM2-1.7B-Instruct](SmolLM2-1.7B-Instruct/long/comparison.json) | 256 | 32 × 2 | 112.31 | 120.50 | 1.073 (1.071–1.075) | 32/32 |
| [SmolLM2-135M-Instruct](SmolLM2-135M-Instruct/comparison.json) | 64 | 16 × 3 | 201.35 | 202.76 | 1.007 (0.997–1.018) | 16/16 |

The eager verifier matched each complete upstream output. On SmolLM2-135M the throughput interval includes 1.0. On the larger targets the paired prompt intervals lie above 1.0 on both workloads. The fixed-width graph on SmolLM2-1.7B ran at 136.68 tok/s but only matched 12/16 full reference outputs. Ordinary and speculative multi-turn chat returned identical text and stop IDs in both tested deployment packages. [Qwen3 chat receipt](Qwen3-4B/chat.json) · [SmolLM2 chat receipt](SmolLM2-1.7B-Instruct/chat.json)

## Reproduction and service use

Use [render.py](render.py) with a messages file, a local checkpoint and a new token panel path. Use [benchmark.py](benchmark.py) on that token panel with the same context and output budget for all arms. The `ar` and `official` arms run stock Transformers through its public generation API. The `muxrt-ar` and `muxrt` arms send requests to separate resident MuxRT service instances. Pass the engine checkout, release binary, optional model-worker interpreter and install cache for those arms. Run one arm at a time. The public [Transformers generation API](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation) documents the upstream prompt lookup options.

[package.py](package.py) assembles the same model package for normal chat deployment. Put the output on the checkpoint's filesystem so the weights can be hard-linked. The package exposes ordinary decoding first and a named `lookup` profile. Supply the fixed grant that fits the target and context. The optional model worker imports PyTorch and Transformers. A graph-enabled package also imports the separately installed AxonMill verifier. This shell example stages a Qwen3-4B package on the tested GPU.

```sh
python3 evidence/lookup/package.py ~/models/Qwen3-4B ~/models/muxrt-packages/Qwen3-4B-PromptLookup \
  --muxrt-root ~/Desktop/infra/MuxRT --grant 12288 --context 1024
```

Use [chat_smoke.py](chat_smoke.py) to send a multi-turn request to the ordinary and lookup profiles, stop on the model's EOS and record the returned text, tokens and number of verification rounds. In production the model package owns chat formatting and stop behavior.
