# Compact GDN block verification

Select `speculative_gdn.install(model, strategy="compact")` on a compatible Qwen3.5 model. All weights and layer shapes are preserved. Ordinary prefill and non-speculative forwards still use the model's baseline implementation.

For a block of T inputs, the snapshot verifier saves every potential recurrent prefix as a K×V matrix. The compact verifier saves each normalized key, value correction and scalar decay. It calculates outputs during the same recurrent pass and applies only the accepted updates to the target state. A single commit launch per layer also advances the depthwise-convolution history. GDN and attention caches keep the existing accepted-input convention. Per-layer recurrent staging uses T×B×H×(K+V+1) FP32 elements. The staged projection for convolution, activations and original recurrent cache have separate lifetimes.

## RTX 5060 Ti results

One real layer shape per workload was exercised with deterministic synthetic projection inputs. Each measurement includes QKV convolution, SiLU, normalization, gates, recurrence and prefix commit. It excludes model weight projections, the LM and draft passes, transport and scheduling. Both variants run in the same process, with alternating trial order and a synchronization at each timing boundary.

| Model dimensions | Batch | Block widths | Verification and commit speedup, median wall across repetitions for each case | Largest absolute state error |
|---|---:|---|---|---:|
| Qwen3.5-0.8B | 1 | 2, 4, 8, 16 | 1.74–2.08× | 4.77e-7 |
| Qwen3.5-4B | 2 | 4, 8 | 1.79–2.12× | 9.54e-7 |

All compared BF16 outputs and convolution histories matched exactly. Zero, one, partial and full prefix commits were checked; zero-commit cases serve as correctness checks. Timings include one, partial and full acceptance. The model-sized speed and fidelity comparisons live in the corresponding decoder benchmark results. [0.8B trials](qwen35-08b.json) · [4B trials](qwen35-4b.json)

```bash
python evidence/speculative-gdn/benchmark.py /models/Qwen3.5-0.8B/config.json /tmp/gdn08.json --widths 2 4 8 16 --trials 5 --repeats 30
python evidence/speculative-gdn/benchmark.py /models/Qwen3.5-4B/config.json /tmp/gdn4.json --widths 4 8 --batch 2 --trials 3 --repeats 20
```

A graph can pass a request-local mirror to `commit_block`. The compact kernel writes the graph and request states in the same launch; later rounds reuse the allocated key, delta and decay buffers. A separate B1 replay for widths 2 and 8 validated both destinations bitwise and compared mirrored commits to the snapshot path. An end-to-end Qwen3.5-0.8B BF16 rollback replay with multiple accepted prefixes matched all 20 reference decode positions. [Mirrored trials and target fixture](mirror-08.json)
