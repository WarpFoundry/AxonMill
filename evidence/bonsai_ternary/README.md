# Ternary Bonsai 1.7B on MuxRT

The study runs the published Prism ML checkpoint on one RTX 5060 Ti (SM120). Both workers use the installed Qwen3 architecture, SDPA, model tokenizer and chat template. The dense worker expands the published ternary codes using their FP16 scales and biases. The packed worker converts each group of 128 affine weights into Prism's 34-byte PQ2_0 block after checking the offsets. The output head shares the input embedding weights. This reference measures execution fidelity after ternarization. Assessing accuracy lost during ternary model training would require a separate model comparison.

The CUDA shared library instantiates the upstream Prism group-128 matvec for one and four activation rows and the pure-tile J128 MMQ prefill kernel for aligned projection shapes. J128 is opt-in on consumer Blackwell in the upstream fork. The study packs activations into the two expected Q8 layouts, including scales, and passes the current MuxRT worker CUDA stream. A Triton matmul with FP16 inputs and FP32 accumulation handles other unaligned projection shapes. The experiment loads the operators in a packaged worker. No llama.cpp server or scheduler participates. [Prism CUDA source revision](https://github.com/PrismML-Eng/llama.cpp/tree/43f31f400c66dd44ce52a044119db77c271fed06/ggml/src/ggml-cuda) · [Published checkpoint](https://huggingface.co/prism-ml/Ternary-Bonsai-1.7B-mlx-2bit/tree/5f3e306330f636cfc6c6241b4850fae6711c5985)

## Measurements

The short prompts contain 296–325 input tokens and the long prompts contain 1,024 each. Both packages received identical token IDs from the repository's frozen throughput screen. Each timed repeat processes four requests, generating 17 tokens per sequence. Decode excludes the first output. Each shape has one warmup and two measured repeats in alternating model order. Rates use total tokens divided by total engine phase time. Batch-four rates are aggregate.

| Prompt, batch | FP16 prefill tok/s | Packed prefill tok/s | FP16 decode tok/s | Packed decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| Short, 1 | 10,961 | 13,872 | 88.4 | 84.1 |
| Short, 4 | 11,229 | 14,632 | 266.9 | 292.0 |
| Long, 1 | 12,889 | 16,904 | 85.6 | 82.6 |
| Long, 4 | 11,655 | 13,685 | 278.1 | 330.0 |

The two warm workers used 3,448,576,512 and 465,617,568 bytes of their respective CUDA pools (FP16, packed). Their fixed grants were identical at 6,306 MiB. The used-byte ratio describes live allocations at the warmup boundary. A deployment intending to free capacity for another model would need a smaller separately profiled grant.

Both packages answered three chat checks identically. Cached teacher forcing on the fixed 64 ordinary and 32 agent samples scored the first eight available target tokens per sample, 730 positions in total. Mean sample-weighted full-vocabulary KL was 0.0001995 for ordinary samples and 0.0002221 for agent traces. This was a compatibility and throughput experiment on one GPU. [Timing pairs, samples, outputs and receipts](results.json)

### BF16 decode comparison

The BF16 reference expands the same published ternary checkpoint and casts all model parameters to BF16. The packed worker keeps its FP16 activation input and the same compiled Prism operators as in the FP16 run. Both workers received the same prompts on the same RTX 5060 Ti. After one warmup, six timed repeats alternated execution order. Each repeat covers four fixed prompts and 64 decoded tokens per worker per shape. The reported time per step advances all sequences in the batch by one token.

| Input tokens | Batch | BF16 tok/s | Packed tok/s | Throughput change | BF16 ms/step | Packed ms/step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 296–325 | 1 | 89.1 | 83.3 | −6.5% | 11.23 | 12.01 |
| 296–325 | 4 | 265.6 | 299.7 | +12.8% | 15.06 | 13.35 |
| 1,024 | 1 | 86.3 | 84.2 | −2.4% | 11.59 | 11.88 |
| 1,024 | 4 | 275.9 | 333.6 | +20.9% | 14.50 | 11.99 |

All six paired repeats agreed on the direction of each change. At the warmup boundary the BF16 worker used 3,448,576,512 bytes of its pool and the packed worker used 465,617,568 bytes. Both grants remained at 6,306 MiB. The sample-averaged full-vocabulary KL from BF16 to packed was 0.000459 for ordinary samples and 0.000463 for agent traces.

This adapter quantizes the input to Q8 separately for each of the seven projections per decoder layer and the output head, then casts each projection output from FP32 to FP16. Across 28 layers, this gives 197 activation packing calls per decode step, including repeated packing of the shared Q/K/V input and the shared gate/up input. The timings include attention, cache handling and token selection. They do not attribute elapsed time to individual operators. [Raw BF16 timing pairs, sample IDs, fidelity and memory receipts](bf16-results.json)

## Reproduce

Run from the AxonMill root with the MuxRT and RSI worker environment from the project workflow. Set the following paths to a checkout of the pinned Prism revision, a local snapshot of the pinned model, a new experiment directory, and a CUDA toolkit with SM120 support. The model snapshot must include its tokenizer, chat template, config, weights and applicable license files. Keep the workspace on the same filesystem as the snapshot for hardlink-based package staging.

```sh
study=evidence/bonsai_ternary
ggml="$PRISM_CHECKOUT/ggml"
"$CUDA_HOME/bin/nvcc" -O3 --std=c++17 -arch=sm_120 --shared -Xcompiler=-fPIC \
  -I"$ggml/include" -I"$ggml/src" -I"$CUBLAS_INCLUDE" \
  "$study/decode.cu" -o "$KERNEL_OUTPUT"
"$WORKER_PYTHON" -m evidence.bonsai_ternary.run "$BONSAI_SNAPSHOT" "$KERNEL_OUTPUT" "$NEW_RUN"
```

To reproduce the BF16 comparison, append `--reference-dtype bfloat16 --timed-repeats 6` and use a fresh run directory.

The study writes chat outputs, per-repeat speed measurements and per-sample KL to the run directory. It retains the warmup grant receipts in `instances.json`. The model and the locally compiled shared library are outside Git.

## Cached decode activity trace

On the same GPU and BF16 study packages, a CUPTI 13 collector recorded concurrent kernels, memory copies and memory sets around one MuxRT decode step after the first three generated tokens. Batch one used the first short prompt (325 tokens), and batch four used the entire short panel. Each package and batch had an untraced warmup and three separate traced requests. Values are arithmetic means in milliseconds per traced step. Device-active time is the union of event intervals. Gap time is the uncovered time between the first and last device event.

| Package | Batch | Projection kernels | Activation packing | Device-active | Gaps | Device events |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1 | 8.635 | 0 | 10.592 | 1.702 | 1,620 |
| Packed | 1 | 1.364 | 0.186 | 3.650 | 11.229 | 2,021 |
| BF16 | 4 | 9.573 | 0 | 14.162 | 1.301 | 1,750 |
| Packed | 4 | 1.486 | 0.194 | 6.462 | 8.858 | 2,151 |

Each step contains 197 matrix projections. Packed projection kernel execution is over six times faster at both batch sizes, while the adapter issues smaller operations and the trace shows longer intervals between device activities. CUPTI tracing changes launch timing. Use the uninstrumented benchmark above for user-visible speed. Device-only events cannot attribute a gap to Python, the driver or synchronization individually. [All 12 trace summaries](decode-trace.json)

Build the study-only probe with headers matching a Blackwell-capable CUPTI 13 library. Set `CUPTI_INCLUDE` and `CUPTI_LIB_DIR` to their directories. Use the BF16 experiment directory from the preceding section as `BF16_RUN`.

```sh
export BONSAI_TRACE_LIB="$PWD/.runs/bonsai-study/activity.so"
g++ -O2 -shared -fPIC -I"$CUPTI_INCLUDE" -I"$CUDA_HOME/targets/x86_64-linux/include" \
  evidence/bonsai_ternary/trace_activity.cpp -L"$CUPTI_LIB_DIR" -Wl,-rpath,"$CUPTI_LIB_DIR" \
  -lcupti -o "$BONSAI_TRACE_LIB"
"$WORKER_PYTHON" -m evidence.bonsai_ternary.trace "$BF16_RUN" "$NEW_TRACE_RUN"
python3 evidence/bonsai_ternary/summarize_trace.py "$NEW_TRACE_RUN"
```
