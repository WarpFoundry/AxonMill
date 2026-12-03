# First-generation DFlash against the SGLang release

Use the original Linux/amd64 SGLang image identified by its [digest](image.json). Mount the publisher's BF16 target and its matching block-16 draft at `/model` and `/draft`. The dense and recurrent target packages render the same [message histories](../../mtp/qwen35-4b/confirmation-messages.jsonl) using their own chat templates. The client uses the rendered token IDs and times the complete request at batch one. Warm every prompt, then measure five passes of the 16 prompts at 64 generated tokens. A unique cache key is used on every request, including warmup. The recorder checks that SGLang reports zero cached prompt tokens.

The following arguments configure the stock server in the image. For a dense target add `--disable-radix-cache`. For a Qwen3.5 hybrid target use `--mamba-radix-cache-strategy extra_buffer --max-mamba-cache-size 6 --max-total-tokens 2048` to retain reversible recurrent state within the device budget. This release requires five recurrent slots per active request with this configuration. The automatic pool provided only one on the local card. Six explicit slots allowed the official scheduler to admit requests with its target and draft CUDA graphs enabled. The GPU is an RTX 5060 Ti with 16 GiB of dedicated memory.

```sh
python3 -m sglang.launch_server \
  --model-path /model --host 0.0.0.0 --port 8080 --context-length 1024 \
  --max-running-requests 1 --mem-fraction-static 0.85 --chunked-prefill-size 512 \
  --cuda-graph-max-bs-decode 1 --attention-backend triton \
  --speculative-algorithm DFLASH --speculative-draft-model-path /draft \
  --speculative-dflash-block-size 16 "$@"
```

Run `python3 evidence/mtp/sglang.py URL PANEL TRIALS --warm-panel --repeats 5 --isolate-prefixes`. Collect the engine trials with the [MuxRT service runner](../benchmark.py). Run each implementation in isolation. From the AxonMill root, `python -m evidence.dflash.compare OUTPUT official=SG_TRIALS muxrt=MUX_TRIALS --evaluator RSI_CHECKOUT --stop-id EOS` archives compressed trial transcripts and computes direct throughput and paired output agreement. Supply every configured stop ID to calculate agreement through the first stop.

On dense Qwen3-4B the first service arm reached 79.41 tok/s against 91.56 for SGLang. The full 80-request records include returned tokens and client wall times, with zero reused prefix tokens. A separate one-pass reference run recorded the newer API's per-request proposal counters. All 16 reference outputs reproduced the corresponding outputs in the timing run. [Paired timing and fidelity](Qwen3-4B/comparison.json) · [Reference counters](Qwen3-4B/official-counters.jsonl.gz)

On Qwen3.5-4B the resident hybrid verifier reached 80.04 tok/s and reproduced 10/16 complete outputs vs SGLang at 86.59 tok/s. The preceding eager transaction profile reached 79.24 with 8/16 exact. The graph path took 1,730 verification rounds across 80 requests, SGLang 1,725. [All three request traces and paired statistics](Qwen3.5-4B/comparison.json)

The mixed-window draft context projection and the target's packed parallel projections increased hybrid service throughput to 81.90 tok/s. The combined configuration reproduced 10/16 full SGLang outputs and 10/16 through the first stop. Both arms used BF16 target and draft weights. The remaining throughput gap to SGLang was 5.41%.

The dense residual verifier with per-layer packed draft KV measured 85.54 tok/s. Materializing all layers' context KV in one strided GEMM while packing each layer's noise Q/K/V measured 85.50. The fastest dense MuxRT arm on the mixed panel was `residual` at 85.54, compared with 91.56 tok/s in stock SGLang. It matched 11/16 full outputs. SGLang ran 388 verifier steps in one instrumented 16-request pass. For the shared-context profile MuxRT ran 385 per pass. The remaining end-to-end latency difference persists at comparable verification counts.
