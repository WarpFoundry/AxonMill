# Local Qwen3.5-0.8B qualification

This record describes an earlier experiment. See the [validation index](https://github.com/WarpFoundry/AxonMill/blob/main/evidence/README.md) for current package results.

On one GeForce RTX 5060 Ti, MuxRT ran both sides of every comparison. Two search rounds measured eleven recipes. The TVM SwiGLU, grouped projections, SDPA and Triton RMS affine combination retained the original BF16 weights. No compatible single edit cleared the next 2% improvement threshold. FP8 passed the mean KL limit but fell below the decode target. Structured channel pruning exceeded the KL limit. Timing fluctuations can change which closely ranked recipe wins.

## Qualification against eager BF16

The search used 18 samples from 18 domains. Independent confirmation used the remaining 65 samples with at most 1024 input tokens. These fixed workload panels exercise text inference. The speed panels contain short LongBench excerpts and 1024-token inputs. Each holdout speed setting used four inputs, three paired repetitions and 17 generated tokens.

Quality pass (mean KL limit 0.05, 65 samples, 14897 positions).
Mean sample KL 0.00102566208826499
P95 sample KL 0.0009464481963690212
Maximum sample KL 0.012310375727450976

| Panel | Batch | Prefill (base → candidate, tok/s) | Decode (base → candidate, tok/s) |
| --- | ---: | ---: | ---: |
| short | 1 | 13,741.41 → 13,797.36 (1.004×) | 73.48 → 76.70 (1.044×) |
| long | 1 | 21,498.40 → 23,642.84 (1.100×) | 73.42 → 75.48 (1.028×) |

## Exported artifact against default Transformers attention

An independent MuxRT launch loaded the published package, checked its file hashes and returned `42` for a templated arithmetic chat. The reference below used the same source weights with the library's automatic attention selection. The four-input warmup was separate from the timed prompts. This is an additional comparison on the confirmation examples and was not used to choose the recipe.

Quality pass (mean KL limit 0.05, 65 samples, 14897 positions).
Mean sample KL 0.0003744519805770726
P95 sample KL 0.0008532675897331894
Maximum sample KL 0.0009358362188201154

| Panel | Batch | Prefill (base → candidate, tok/s) | Decode (base → candidate, tok/s) |
| --- | ---: | ---: | ---: |
| short | 1 | 13,671.81 → 13,554.07 (0.991×) | 73.03 → 73.73 (1.010×) |
| short | 4 | 21,306.50 → 21,505.29 (1.009×) | 285.85 → 280.68 (0.982×) |
| long | 1 | 23,420.47 → 23,620.73 (1.009×) | 76.73 → 74.40 (0.970×) |
| long | 4 | 22,237.74 → 22,620.16 (1.017×) | 287.15 → 280.28 (0.976×) |

## Scope

The measured convergence applies to the declared neighborhood and batch-1 objective. GPU busy percentages in the evidence use whole-device telemetry sampled during request windows. They do not measure peak tensor-core throughput. End-to-end RPC latency, very long contexts, task accuracy and other GPUs require separate measurement.

[Machine-readable evidence](https://github.com/WarpFoundry/AxonMill/blob/main/evidence/rtx5060ti-qwen08b/qualification.json) · [Eager baseline](https://github.com/WarpFoundry/AxonMill/blob/main/evidence/rtx5060ti-qwen08b/eager-b1.json) · [Default Transformers baseline](https://github.com/WarpFoundry/AxonMill/blob/main/evidence/rtx5060ti-qwen08b/stock-b1-b4.json)
