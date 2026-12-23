# Quantization and fidelity policy

For the supported BF16 text workflow, start with [hybrid export](hybrid.md). The protocols below cover experimental strategies and have their own dependencies.

Use a maximum sample-mean KL of **0.005 nats** for the bundled text profile. This is a tenfold reduction from the first pilot's 0.05 ceiling. Compute the gate on the raw value, including equality. Always retain sample-level, P95 and maximum KL for diagnosis. On the pilot search samples, the BF16 TVM combination measured 0.00144 against eager BF16, the gate-only W8A8 candidate measured 0.00494 and the wider FP8 candidate measured 0.02383. These observations informed the budget. They are specific to the model, calibration panel and reference. The number does not represent a task accuracy percentage.

For intuition, Pinsker's inequality and averaging imply that a mean KL of 0.005 nats bounds the corresponding mean total variation by 0.05. This applies to the measured distributions over 127 teacher-selected token IDs plus the tail bucket. Changes inside the tail and rare individual regressions can be hidden by that average. Compare against stock dispatch in the same MuxRT worker, with identical weights, tokenizer and prompts.

## Implemented candidates

The weight-only plugin calls the installed torchao 0.13 quantizer in a short-lived offline process. It removes selected BF16 tensors from the staged safetensors checkpoint, serializes torchao's actual packed representations and records the affected modules, bit width and library version. The MuxRT worker loads the prepacked weights and invokes torchao's linear dispatch. Runtime initialization checks version and tensor shape. The output package owns both the remaining safetensors and the quantized weights. [torchao 0.13 source](https://github.com/pytorch/ao/blob/v0.13.0/torchao/quantization/quant_api.py)

| Recipe | Weight selection in the Qwen pilot | Reason to measure |
| --- | --- | --- |
| W8A16 | All 24 text MLP gate projections | Keep activations in BF16 and isolate weight quantization error. |
| W4A16, group 64 | All 24 text MLP gate projections | Test denser packing and real tensor-core-tiled dispatch. |
| Mixed W4A16, group 64 | Gate projections in layers 4, 8, 12, 16 and 20 | Measure the quality and speed tradeoff at lower coverage. |
| BF16 controls | Unmodified weights, fused operators and grouped projections | Establish whether quantization adds value over operator optimization on this GPU. |

The selectors belong to the hardware/model profile. The plugin accepts a regex over checkpoint parameter names. The original BF16 export remains available if every candidate misses either gate. The default proposer contains no pruning seed or neighbor. Existing pruning plugins remain available to an explicitly selected profile.

## Other open-source approaches reviewed

- **AWQ** uses calibration activations to guide weight scaling before low-bit packing. Its upstream implementation includes real W4A16 CUDA kernels. A future candidate would need an architecture-appropriate scaling map, frozen calibration prompts disjoint from evaluation, and an operator supporting its packed layout. [MIT Han Lab AWQ](https://github.com/mit-han-lab/llm-awq)
- **GPTQ** uses approximate second-order information from calibration data to compensate for quantization error as weights are quantized. The quantizer and the on-device packed-matmul backend are separate integration choices. [GPTQ implementation](https://github.com/IST-DASLab/gptq)
- **HQQ** offers data-free weight quantization and several inference backends. **GemLite** provides Triton low-bit kernels. They are candidate weight and operator providers for the same package interface. No performance result from another GPU is used for promotion here. [HQQ](https://github.com/dropbox/hqq) · [GemLite](https://github.com/dropbox/gemlite)

## Native Blackwell NVFP4

The replay catalog includes two W4A4 candidates. The default catalog uses the full MLP variant. `nvfp4-gate` packs the MLP gate projections and `nvfp4-mlp` packs the gate, up and down projections. The package contains E2M1 weights, swizzled E4M3 block scales (16 values per scale) and a per-weight-tensor scale. At inference, torchao packs the live activations and PyTorch dispatches a block-scaled FP4 GEMM with BF16 output. The same path handles single-token decode. It preserves the rest of the original model and requires compatible BF16 linear weights with dimensions divisible by 64. No pruning or draft model is involved. The tested worker uses torchao 0.13 and PyTorch 2.8 with CUDA 12.8 on SM120.

Select either or both recipes with the catalog runner and compare them against the stock package on the same GPU. Each receives the fixed fidelity and throughput screen. The two coverage levels distinguish the impact of packing more projections. Activation conversion and output scaling are included in the timed forward.

The [RTX 5060 Ti measurements](../evidence/nvfp4-blackwell.json) include cuBLASLt FP4 dispatch records and two MuxRT screens on Qwen3.5-0.8B. In the hardware-profiled run, the complete MLP recipe reached 1.0391 times the stock prefill rate and 0.7181 times the stock decode rate. Its mean sample KL was 0.28962 for flat inputs and 1.06446 for agent inputs. Both NVFP4 recipes remain available for other workloads. Neither passed the 0.005 fidelity ceiling on this checkpoint.
