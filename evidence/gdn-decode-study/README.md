# BF16 gated DeltaNet decode study

This study measures a package-local implementation on Qwen3.5-0.8B and an RTX 5060 Ti. The baseline MuxRT worker uses SDPA for full attention and FLA 0.5.2 for chunked prefill and fused recurrent updates. The causal convolution uses the Transformers fallback. The dependency warning printed at startup is shared by all four optional operations.

On the 290-token batch-one prompt the instrumented decode step took 14.50 ms. The gated DeltaNet blocks occupied 6.50 ms, including 1.45 ms for the recurrent rule and 0.65 ms for convolution. At batch four and 1024 input tokens, the same blocks occupied 7.32 ms of a 16.11 ms decode step and 98.58 ms of a 184.28 ms prefill. Each region includes scheduling gaps between events. Instrumentation adds overhead. The separate paired throughput measurements below used workers without these timing hooks. [Region timings](profile.json)

A whole-block graph capture failed in the fixed-pool worker during the FLA Triton launch. The launcher rejected a pointer argument during capture. The experimental package captures the input-side operations, including four BF16 projections, the convolution update and gate computation. Each graph owns staging buffers and copies convolution state from and back to the current request. The recurrent kernel consumes outputs allocated before capture. The package uses its original weight values, FLA recurrence and gated norm. The package emitter requires the verified architecture forward. Graphs are enabled for cached single-token steps at batch sizes 1 and 4 in this study. Prefill, masked calls and other batch sizes use the original forward. Graph creation for a new batch shape incurs a one-time cost.

## Paired MuxRT measurements

| Prompt and batch | Base decode tok/s | Graph decode tok/s | Decode throughput ratio | Prefill throughput ratio | Combined phase speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short, 1 | 78.6 | 92.6 | 1.178× | 0.981× | 1.139× |
| Short, 4 | 285.9 | 338.6 | 1.184× | 1.004× | 1.117× |
| Long, 1 | 77.0 | 89.4 | 1.161× | 0.997× | 1.107× |
| Long, 4 | 292.4 | 342.8 | 1.172× | 0.999× | 1.058× |

The fixed speed screen generated nine tokens per sequence. Combined speedup divides baseline by candidate elapsed prefill plus decode engine time, excluding RPC, queuing and client-side work. The geometric mean ratios were 1.174× for decode and 0.995× for prefill. BF16 self-replay also measured 0.996× for prefill. The normal screen rejected this decode-only candidate under its 1.01× minimum for both phases. The default catalog and release policy remain the same. [Measurement receipt](results.json)

The cached-decode check visited 481 target positions across 64 flat samples and 246 positions across 32 agent samples. All 727 full-vocabulary logit vectors matched exactly. All 28 alternating generation pairs produced identical token IDs (1,190 tokens per implementation). Across six measured pairs per shape, median decode throughput ratios ranged from 1.154× to 1.200×. These sample-level checks do not replace full-bank release qualification.

## Reproduce

Use the environment described in the [catalog workflow](../../docs/catalog.md). From the repository root, run the catalog study with the same model revision, followed by the separate cached-decode check.

```sh
python -m axonmill run /models/Qwen3.5-0.8B --hub Qwen/Qwen3.5-0.8B \
  --revision 2fc06364715b967f1860aea9cf38778875588b17 \
  --prepared /prepared/source --catalog profiles/gdn-decode-study.json \
  --runs /experiments/gdn --screen-only
python -m evidence.gdn-decode-study.validate /prepared/source \
  /experiments/gdn/run-ID/fidelity-panels /experiments/gdn/cached-validation
```

The second command scores up to eight recorded target tokens per sample. It prefills once per sample, takes each teacher-forced step through the cache and compares the full logit vectors and forward KL against the eager package. It also alternates fresh baseline and candidate generation requests, rotates frozen prompts, checks greedy token equality and excludes the first timing pair per shape. Its 8192-token context accommodates the frozen agent histories. Published numbers apply to this checkpoint, software stack and device.
