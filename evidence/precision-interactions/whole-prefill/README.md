# Whole-worker BF16 prefill screen

The new balanced build fails answer retention. Do not enable it in MuxRT.
On December 23, 2026 we used a single SM120 binary on one RTX 5060 Ti.
It used a balanced FP32 sum of squares for all hidden widths through
4096, combined with late normalization of the tiled attention result.
Weights, activations and KV used BF16, recurrent state used FP32 and
the existing greedy selector was unchanged. No labels entered execution.

| Qwen3.5 | Control / 384 | Balanced / 384 | Lost control | Lost across both peers | Lost original model |
|---|---:|---:|---:|---:|---:|
| 0.8B | 109 | 105 | 4 | 2 | 1 |
| 2B | 131 | 135 | 1 | 0 | 1 |
| 4B | 185 | 190 | 1 | 2 | 3 |

All 1152 forward choices and selected-token log probabilities reproduced
in reverse. The 2B total masks one lost native answer. On 4B, every
candidate and the control missed question 11095, which both peer builds
answered correctly. This rules out selecting among these seven workers
to fix all losses. It says nothing about untested implementations.

The [report](report.json) also includes six earlier experiments. Some
have only forward captures. They are useful for rejection only. The 0.8B
peer inputs are the two independent installed runs. They agree on choices
and differ on one score. The native 0.8B control covers the additional
correct answers required by earlier runs. The two larger sizes use
rebuilt and archived Hyperflare runs. No fresh timing claim is made.

## Reproduce

Use [MuxRT 57dc7d7a](https://github.com/WarpFoundry/MuxRT/tree/57dc7d7a)
and the 0efcfcf2 installed host. In an isolated checkout apply
`experiment.patch` with `patch -p1`, then run
`MUXRT_HYBRID_ARCH=sm_120 sh extensions/hybrid-cuda/build.sh OUTPUT`
with the same CUDA 13 toolkit and cuBLAS headers. Use
`replays/benchmarks/decoder_panel/capture-worker.sh` with the host,
OUTPUT/hybrid/worker, original checkpoint, corresponding source manifest,
question panel and a new capture path. The script verifies the original
weights, then collects one greedy token at context 1024 and concurrency one.

From the AxonMill root, set PYTHONPATH to that root or install this
revision. Run `bash evidence/precision-interactions/whole-prefill/evaluate.sh MUXRT_DIR QUESTIONS`
and compare stdout with report.json. Exit 1 is the expected rejection.
