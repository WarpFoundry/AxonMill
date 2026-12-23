# Comparing kernel strategies

For the supported BF16 text workflow, start with [hybrid export](hybrid.md). The protocols below cover experimental strategies and have their own dependencies.

AxonMill fixes the workloads, checkpoint and MuxRT worker first. A strategy changes the implementation of a bounded part of the model. Batch size, sequence length, dtype, layout and the GPU determine which implementation wins. All reported speedups compare against the stock model executed by the same MuxRT worker.

| Strategy | Fusion boundary | Role in the experiment |
| --- | --- | --- |
| Stock HF | Library linear layers and activation | Common BF16 reference |
| Triton AOT | SiLU and multiplication | Emits an SM-specific cubin. Both projections use the reference linear implementation. |
| TVM TensorIR AOT | The same SiLU and multiplication | Emits a cubin with the same CUDA launch ABI. The current recipe uses a fixed 256-thread schedule. |
| Local Triton projection region | Gate projection, up projection, SiLU and multiplication | One launch loads an input tile for both projections and writes the product once. Down projection stays separate. Applies to compatible dense BF16 MLPs. |
| Reference-order RMS | Normalization affine step | Independent control. Each of the three candidates also runs with this exact same RMS lowering. |

The upstream SGLang NVIDIA megakernel plugin specializes individual model steps for a particular hardware and parallel topology. Its documented Qwen3.5 target is the 397B-A17B NVFP4 model on eight GB200 or GB300 GPUs. It has verify, draft and optional prefill slots. The pilot here uses dense Qwen3.5-0.8B BF16 on one SM120 GPU. The source checks the MoE architecture name and limits the GPU ISA to SM100 or SM103. Its accepted TP-size list includes 1, 2, 4 and 8. The eight-GPU row is the documented topology for the cited checkpoint. These architecture and ISA checks exclude the pilot independently of the TP setting. The local fused projection region tests one transferable idea and has its own strategy ID. [Plugin contract](https://github.com/sgl-project/sglang/blob/cdd7330b41f97f44bcf66010ba53f62f2b400e02/python/sglang/kernels/README.md) · [Executable model and ISA checks](https://github.com/sgl-project/sgl-nvidia-mega/blob/d52387873513e615f63177e14861831656f92f83/sgl_nvidia_mega/qwen3_5/spec.py) · [Qwen deployment](https://github.com/sgl-project/sgl-nvidia-mega/blob/d52387873513e615f63177e14861831656f92f83/docs/models/qwen3_5.md)

Triton gives the author direct control over tiles and fused epilogues. Combining multiple operations can reduce intermediate traffic and launches but can also waste matrix tiles at small batch sizes or lose optimized library GEMM performance. TVM can also tune schedules on the target GPU. The fixed TVM recipe isolates the current implementation and leaves additional schedule searches as different experiments. [Triton matrix multiplication tutorial](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) · [TVM MetaSchedule](https://tvm.apache.org/docs/deep_dive/tensor_ir/tutorials/meta_schedule.html)

## Reproduction

Run the following with the compiler and MuxRT environment used to create the Blackwell experiment.

```sh
python -m axonmill kernel-study /path/to/search-workspace --prepared /path/to/pinned-source
```

The [versioned matrix](../profiles/kernel-study.json) contains seven candidates. The command acquires the same workspace lock as search and release qualification. It verifies the prepared source, checkpoint hashes, evaluator revision, GPU, MuxRT executable and frozen fixtures. It reuses completed per-recipe measurements within that experiment and runs missing cases through MuxRT. New compiler libraries or kernel revisions require a fresh workspace.

Each candidate receives the fixed 96-sample KL screen and paired short/long prefill and decode at batches 1 and 4 on the pilot profile. Both ordinary and agent banks must meet the 0.005 KL ceiling. Both geometric mean speedups must reach 1.01, with a minimum case ratio of 1.00. All passing candidates receive the separate 512-sample confirmation. Rank the confirmed candidates by the weaker of the two geometric mean speedups. The comparison file under `kernel-study/comparison.json` includes per-case throughput, eligibility and any measurement failures. Release qualification also requires the full throughput matrix and full quality banks. Small differences between feasible recipes warrant repeated paired measurements before deployment.

## Pilot result

The seven measured strategies completed the 96-sample screen on dense Qwen3.5-0.8B and the RTX 5060 Ti. The ratios below are geometric means over four MuxRT cases, relative to the paired stock base. A value above 1 favors the candidate.

| Strategy | Prefill | Decode | Screen |
| --- | ---: | ---: | --- |
| Triton SwiGLU | 0.9974 | 0.9657 | Rejected |
| TVM SwiGLU | 0.9896 | 0.9880 | Rejected |
| Local Triton projection region | 0.8794 | 0.9939 | Rejected |
| Reference-order RMS | 1.0190 | 1.0123 | Advanced |
| Triton SwiGLU with RMS | 1.0052 | 0.9780 | Rejected |
| TVM SwiGLU with RMS | 0.9888 | 0.9547 | Rejected |
| Local projection region with RMS | 0.9659 | 1.0225 | Rejected |

RMS passed the independent 512-sample KL checks and averaged 1.0166× prefill and 1.0175× decode. Its shortest batch-one prefill case measured 0.99949× against the 1.00000× floor. The protocol retained the stock model. The observed 0.05% difference on that case is too small to establish a meaningful slowdown from this run. No candidate advanced to full release evaluation in this study. [Per-shape rates, calibration and qualification decisions](../evidence/stock-quantization/kernel-study-v1.json)

## Whole-model decode

The catalog recipe `dense-decode-megakernel` compiles a CUDA cooperative kernel specialized to the checkpoint dimensions and the selected GPU ISA. Its first binding accepts BF16 dense Qwen3 causal LMs with full grouped-query attention, Q/K RMS normalization, default rotary embeddings, SiLU, and bias-free projections. It checks the live weights when MuxRT opens the package. The recipe owns its weight layout and runs alone. Qwen3.5 hybrid attention and quantized layouts require separate bindings.

For a single sequence, MuxRT runs the package's standard prefill. At the first decode step the binding copies the live KV prefix into request-owned storage sized for the prompt and requested generation limit. The copy is included in decode timing. Peak memory at the transition includes both KV layouts. One cooperative launch per subsequent token covers the embedding lookup, all decoder layers, KV updates, final normalization and vocabulary projection. Greedy token selection stays in the worker. Batched generation uses the original model path. The builder needs a CUDA toolkit with `nvcc` for the selected ISA. The deployed worker loads the compiled library. Cooperative launch support is checked at startup.

To reproduce the frozen screen, use the worker environment described in [the catalog guide](catalog.md) and a prepared source tree from a previous run.

```sh
python -m axonmill run /path/to/checkpoint --hub Qwen/Qwen3-0.6B \
  --prepared /path/to/run/source --runs /path/to/experiments \
  --only dense-decode-megakernel --screen-only
```

Quality scoring replays the teacher tokens through the cooperative decoder. For the fixed banks the first observed position comes from prefill and each later position comes from the live decode cache. Each request starts with fresh cache state. The reference uses its usual causal forward. Both sides use the existing teacher-aligned top-127 plus tail KL calculation. For directed generation checks the candidate's `rsi-generate` output reports the number of completed plugin calls in `decode_plugin_steps`.

On the RTX 5060 Ti, the fixed Qwen3-0.6B screen measured 99.1 to 183.0 decode tokens/s on short batch-one prompts and 98.6 to 123.4 on 1,024-token batch-one prompts. Across both prompt lengths and batches 1 and 4, geometric mean speedups were 0.9952 for prefill and 1.2265 for decode. The 96-sample screen covered 73,753 positions in 529 seconds of fidelity evaluation. Mean sample KL was 0.001479 for flat inputs and 0.001552 for agent trajectories. The prefill and per-shape speed gates rejected promotion, so the catalog retained the recipe and the run exported its baseline. See the [target-specific measurement record](../evidence/dense-decode-megakernel.json).

### Masked verification on grouped-query checkpoints

For a dense Qwen3 SDPA target, `runtime.dflash_dense.fused_verifier(model, capacity, grouped_query_rows=True)` binds the attention implementation before target graphs capture. A package with another verifier can call `runtime.masked_query_groups.bind(model)` on its validated dense Qwen3 target. The operator preserves a separate mask row for every query position, including siblings in a verification tree.

A release can select `masked_query_groups:bind_shared` for dense Qwen3 instead. The binding scopes repeated rows to one explicit 4-D mask forward on the model body. Full-attention layers with the same mask object and group count share the expansion. A new call starts a fresh scope even when it updates the same mask tensor in place. CUDA Graph capture records the expansion and replays it with the current mask. Plain prefill and other model instances retain their own attention setup.

A Qwen3.5 MTP package can set `grouped_query_rows: true` and `norm: "static_gain"` in the decoder options. Ship `masked_query_groups.py` and `static_gain.py` with the decoder module. Only full-attention layers of the target and MTP head bind the grouped operator. The immutable gain is computed from the selected checkpoint after loading it, including the MTP weights. The options preserve the package's existing cache ownership and scheduling boundaries.
