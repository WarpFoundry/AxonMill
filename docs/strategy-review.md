# Strategy review, 1 December 2026

This record describes an earlier experiment. See the [validation index](https://github.com/WarpFoundry/AxonMill/blob/main/evidence/README.md) for current package results.

The default catalog now asks five independent questions per compatible model and device. The previous catalog offered 49 executable recipe names plus one upstream reference. Many names selected the same operator with a different compiler, a Qwen-specific layer list, or a fixed composition. The original file is available for explicit replay. In an earlier sweep of 46 recipes on Qwen3.5-0.8B, 23 missed fidelity and 23 missed throughput. Those outcomes belong to that checkpoint, device and protocol. [Default catalog](../profiles/strategy-catalog.json) · [Replay catalog](../profiles/replay-catalog.json) · [Historical results](https://github.com/WarpFoundry/AxonMill/blob/main/evidence/catalog-sweep.json)

## Which candidates earn a default run?

| Candidate | What the comparison measures | Scope |
| --- | --- | --- |
| Packed gate/up projections | Combining two dense linear projections on the same input | Standard gated MLP, compatible plain linear layers |
| DeltaNet gates | Combining two adjacent gate equations and precomputing constant decay | Pinned model source must contain the supported equations |
| Dense decode megakernel | Removing launches across a complete batch-one decode step | Implemented for dense Qwen3. An earlier Qwen3-0.6B short-prompt test measured 1.85× decode at batch one. Other batch sizes use the reference path. |
| Integer W4A16 control | Weight-only int4 on the gate projection, group size 64, BF16 checkpoint | A control for the cost of the existing torchao pack and kernel |
| Floating W4A4 control | Packed NVFP4 weights and dynamically packed activations on all three MLP projections | The target must support the packed GEMM. Activation packing counts toward latency. |

FP8, integer 8-bit, gate-only NVFP4 and hand-selected mixed-layer controls remain available by name. They can be relevant to other hardware or memory targets. The integer 4-bit and floating 4-bit controls above cover different projection sets, so their difference cannot be attributed solely to precision. [Dense decode measurements](https://github.com/WarpFoundry/AxonMill/blob/main/evidence/dense-decode-megakernel.json) · [FP4 measurements](https://github.com/WarpFoundry/AxonMill/blob/main/evidence/nvfp4-blackwell.json)

Single-activation Triton and TVM variants belong in the matched compiler study. SDPA selection can duplicate the worker's initial backend. The graph experiment captures individual MLP calls at shape (1, 1). Fixed 16/32-channel pruning, hard-coded layer selections, RMS reductions, affine variants, convolution, the fixed-tile gate/up region and multi-transform bundles remain available for targeted experiments. To reconsider one, identify its target operator or memory bottleneck and compare the exact change against a matched baseline. [Compiler study](kernel-strategies.md) · [Replay instructions](catalog.md)

## Upstream methods considered

| Area | Decision for AxonMill | Evidence required for admission |
| --- | --- | --- |
| Post-training quantization | Prioritize one calibrated weight-only 4-bit family. Profile real activations, select the supported packed format, start with a limited set of projections and allow sensitive layers to stay BF16. Integer AWQ scaling and floating NVFP4 packing have distinct format requirements. | Separate calibration inputs from screening and confirmation, including agent trajectory parents. Record scales, selected modules and packed weight layout. Verify the loaded kernel and benchmark both phases. |
| Operator fusion | Prioritize one profiled region where fusion removes a materialized intermediate. The first experiment should target packed gate/up plus its activation epilogue only if a trace shows that boundary costs time. | Compare to the best unfused implementation on the same shapes and weights. Include layout conversion, numerical comparison and end-to-end traffic or latency measurements. |
| Kernel generation | Use a bounded offline Triton tile/warp search for the selected region. Keep the shape, dtype, device and toolchain with the chosen configuration. Compare CUTLASS/CuTe or TileLang when they enable a specific instruction, layout or fusion. | Compile during optimization, take the winning artifact through the package and MuxRT. Compiler names and tile sizes stay implementation details. |
| Structured pruning | Keep opt-in. Consider calibration-ranked width pruning only for an explicit capacity or latency target and an available recovery budget. | Materialize narrower weights, check aligned kernel dimensions and compare recovered quality to the same unpruned teacher. |
| 2:4 sparsity | Defer. A zero mask in a dense linear layer still calls dense GEMM. | Demonstrate a supported compressed sparse kernel on the actual target and shape, input packing cost, speed and recovered fidelity. |

A November 2026 deployment study selected mixed precision for Qwen3-8B on B200 and found that isolated layer sensitivities did not add up reliably. A separate November study found that useful scale and rotation choices depended on the FP4 format. Both support using held-out validation on the deployment target. Transferring their layer map or latency to SM120 would require new measurements. NVIDIA ModelOpt provides a practical offline PTQ starting point and AWQ describes activation-aware weight scaling. [Mixed precision on Blackwell](https://arxiv.org/abs/2611.21974) · [FP4 PTQ interactions](https://arxiv.org/abs/2611.32873) · [ModelOpt releases](https://github.com/NVIDIA/Model-Optimizer/releases/tag/0.48.0) · [AWQ paper](https://arxiv.org/abs/2306.00978)

CUTLASS documents epilogues that operate on GEMM outputs and Triton supports selecting configurations by shape keys. TileLang is another code generator to compare when it offers a concrete advantage. NVIDIA's Minitron examples include pruning plus distillation, and cuSPARSELt exposes compressed sparse matrix multiplication. These are integration options. Neither compiler installation nor upstream support establishes a MuxRT speedup. [CUTLASS GEMM design](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html) · [Triton autotuning](https://triton-lang.org/main/python-api/generated/triton.autotune.html) · [TileLang release](https://github.com/tile-ai/tilelang/releases/tag/v0.1.16) · [Minitron workflows](https://github.com/NVIDIA/Model-Optimizer/blob/main/examples/pruning/README.md) · [cuSPARSELt](https://docs.nvidia.com/cuda/cusparselt/index.html)

## Implementation findings

| Reviewed path | Finding and disposition |
| --- | --- |
| CLI, catalog, search and hardware profiler | Small default catalog, explicit replay and model/device filtering. The GEMM probe orders available quantization trials. A single gate weight cannot explain attention, recurrent state or an entire decode step. |
| Source, plugin packaging, model bindings and GPU operators | Consolidated the forward-contract check for three whole-MLP replacements. A model with identically named projections can still perform clipping, scaling or other computation. Such layers keep their original implementation. The archived convolution now delegates segmented prefill to the reference implementation or reports it as unsupported. |
| AOT compiler paths and native code | The two AOT paths emit the same SwiGLU operator for their target. The dense CUDA decoder is a separate, architecture-specific implementation with a different execution boundary. Its contract includes teacher-forced token-by-token decode. |
| Campaign, speed and fidelity measurement, report and release | KL resume now checks the package payload including weights and kernels. Timing reuse checks both package payloads and frozen speed inputs. An incomplete or duplicated dataset/batch matrix cannot determine a winner. |
| Panels, fixtures, tests and evidence | The 96-sample screen and 512-sample confirmation use distinct sample IDs and agent parents. A general prefill KL score alone cannot validate a decode-only state change. Archived CUDA graph experiments need stateful decode parity before promotion. Self-replay speed variation also limits interpretation of small timing differences. |

## Measurements on RTX 5060 Ti

For Qwen3.5-0.8B, four candidates applied and the dense Qwen3 decoder was excluded. The fixed screen used 96 quality samples, short and long throughput prompts, and batches 1 and 4. The per-bank KL ceiling was 0.005 and each phase needed at least 1.01×. The candidate must also satisfy the configured shape floor. No candidate advanced to confirmation or full-bank release. BF16 against itself measured 1.001× prefill and 0.990× decode, with a worst shape of 0.967×. Small differences are within the variation seen in this run. [Machine-readable results](https://github.com/WarpFoundry/AxonMill/blob/main/evidence/strategy-review.json)

| Candidate | Prefill speed ratio | Decode speed ratio | Flat KL | Agent KL | Screen decision |
| --- | ---: | ---: | ---: | ---: | --- |
| Packed projections | 0.995× | 1.005× | 0 | 0 | Throughput |
| DeltaNet gates | 1.003× | 1.023× | 0 | 0 | Throughput |
| Integer W4A16 gate | 0.829× | 0.912× | 0.0461 | 0.3266 | Fidelity |
| NVFP4 W4A4 MLP | 1.035× | 0.712× | 0.2896 | 1.0645 | Fidelity |

A separate FlashInfer 0.7.3 W4A16 probe ran the native SM120 CuTe-DSL backend on the first MLP gate weight (3584 × 1024) with synthetic BF16 activations. The reference and candidate took 11.54 and 35.93 µs at one row, 76.61 and 64.36 µs at 290 rows, and 177.21 and 189.73 µs at 1024 rows. One faster shape and approximately 0.995 output cosine do not establish a model-level speed or KL result. Raw FlashInfer W4A16 stays outside the default catalog. [Probe data](https://github.com/WarpFoundry/AxonMill/blob/main/evidence/strategy-review.json) · [FlashInfer packed GEMM API](https://docs.flashinfer.ai/generated/flashinfer.gemm.mm_bf16_fp4.html)

After tightening the MLP matcher, a second MuxRT run rebuilt the packed-projection package. It completed the same 96-sample screen, preserved both quality scores, and again missed the throughput gate. The aggregate dependency warning does not identify which operators ran. A follow-up trace on the same worker found FLA chunk and fused recurrent kernels and the PyTorch causal convolution update. See the [cached decode study](https://github.com/WarpFoundry/AxonMill/blob/main/evidence/gdn-decode-study/README.md) for the measured breakdown.
