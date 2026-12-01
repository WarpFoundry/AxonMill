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

The study writes chat outputs, per-repeat speed measurements and per-sample KL to the run directory. It retains the warmup grant receipts in `instances.json`. The model and the locally compiled shared library are outside Git.
