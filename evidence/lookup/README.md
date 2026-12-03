# Prompt lookup on edge GPUs

These measurements compare the stock Transformers 5.15.0 prompt lookup generator with the MuxRT service. Each model supplies its own tokenizer, chat template and BF16 target. Both arms use SDPA, greedy decoding, four proposed tokens, a maximum matching n-gram of two and a single request in flight. The MuxRT decoder indexes committed tokens on the host and verifies each proposal in the resident model worker. Prefix state is private to each request. No auxiliary checkpoint is needed.

The short panel contains the same [16 message histories](../mtp/qwen35-4b/confirmation-messages.jsonl) in English and Chinese across MMLU-Pro, MBPP, CMRC2018 and CrossWOZ. Each model renders these messages once before both arms run. Each implementation warms every prompt, then completes three passes with a fixed 64-token budget. The [long panel](long-messages.jsonl) has 32 additional prompt IDs, eight per source. Each arm warms four prompts and completes two passes at 256 tokens. Both protocols time prefill and decoding through final token delivery. Data loading, tokenization and service startup occur outside timing.

The comparison reports total output tokens divided by total elapsed time. It also reports token agreement with the independent upstream generator and ordinary decoding. The 95% interval resamples whole paired prompt IDs with all their repetitions. This describes sensitivity to the chosen prompts. It does not measure cross-machine variation or accuracy on the source benchmarks. For the separate EOS column each transcript is cut at its first model stop token; the measured latencies still cover the fixed output budget. Generated tokens exceeding an upstream length cap, if present, are counted in a separate raw-token throughput.

| Checkpoint | Publisher revision | BF16 target |
| --- | --- | --- |
| Qwen3-4B | [1cfa9a72](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c) | Qwen3 |
| SmolLM2-1.7B-Instruct | [31b70e2e](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/tree/31b70e2e869a7173562077fd711b654946d38674) | Llama |
| SmolLM2-135M-Instruct | [12fd25f7](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) | Llama |

## Reproduction and service use

Use [render.py](render.py) with a messages file, a local checkpoint and a new token panel path. Use [benchmark.py](benchmark.py) on that token panel with the same context and output budget for all arms. The `ar` and `official` arms run stock Transformers through its public generation API. The `muxrt-ar` and `muxrt` arms send requests to separate resident MuxRT service instances. Pass the engine checkout, release binary, optional model-worker interpreter and install cache for those arms. Run one arm at a time. The public [Transformers generation API](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation) documents the upstream prompt lookup options.

[package.py](package.py) assembles the same model package for normal chat deployment. Put the output on the checkpoint's filesystem so the weights can be hard-linked. The package exposes ordinary decoding first and a named `lookup` profile. Supply the fixed grant that fits the target and context. The optional model worker imports PyTorch and Transformers. A graph-enabled package also imports the separately installed AxonMill verifier. This shell example stages a Qwen3-4B package on the tested GPU.

```sh
python3 evidence/lookup/package.py ~/models/Qwen3-4B ~/models/muxrt-packages/Qwen3-4B-PromptLookup \
  --muxrt-root ~/Desktop/infra/MuxRT --grant 12288 --context 1024
```

Use [chat_smoke.py](chat_smoke.py) to send a multi-turn request to the ordinary and lookup profiles, stop on the model's EOS and record the returned text, tokens and number of verification rounds. In production the model package owns chat formatting and stop behavior.
