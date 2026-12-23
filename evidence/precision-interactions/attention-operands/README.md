# Separating attention projections from attention arithmetic

On 24 December 2026 we replayed the three 2B and four 4B questions
missed by the default MuxRT worker across archived Hyperflare comparisons.
These are selected failures on a development panel. The reference for
intermediate tensors is AxonMill's exported operation on the observed
inputs. We did not inspect Hyperflare tensors.

| Worker | Rows of the question panel | Attention output elements | Different with recomputed Q/K/V | Different with native Q/K/V | Reference outputs changed by replacing Q/K/V |
|---|---:|---:|---:|---:|---:|
| 2B default | 3 | 4,935,680 | 1,117,082 | 1,116,854 | 1,041 |
| 2B staged rounding | 3 | 4,935,680 | 6,121 | 3,884 | 2,265 |
| 4B default | 4 | 14,876,672 | 30,566 | 11,055 | 19,875 |

The last three columns are pairwise comparisons. They can overlap.
In the 2B default run, changing the reference projection inputs affected
only 1,041 attention elements. More than a million differences remained
on identical Q/K/V. With staged rounding that count fell to 3,884.
The latter worker also changed the inputs reaching subsequent layers,
so these totals cannot isolate a single faulty instruction.

## Decision

Keep the runtime default. The trial disabled the worker's shared fused
rounding flag for rotary embedding, recurrent controls and gated normalization.
The 4B configuration already had the flag off. We ran the two affected
sizes on all 384 questions in both orders without diagnostic copies.
On 2B it recovered two previous misses and scored 133 instead of 131,
but lost two control answers and missed three required peer answers.
On 0.8B it scored 108 instead of 109, lost three control answers and
missed two peer answers. See the [full comparison](report.json).
No timing claims follow from these runs.

## Reproduction

Use [MuxRT 956ee1b8](https://github.com/WarpFoundry/MuxRT/commit/956ee1b8)
and the installed a61f45d6 host. Build hybrid-cuda with CUDA 13, cuBLAS,
`MUXRT_HYBRID_ARCH=sm_120` and `NVCC_PREPEND_FLAGS=-DMUXRT_CAPTURE_OPERANDS`.
In a separate tree replace the assignment beginning `fused=aligned_scan`
in worker.cu with `fused=false;` for the trial. Use capture-worker.sh
with --cuda and the trial rebuilt without the capture flag for the full
panels. For operand capture use direct BF16 imports on one RTX 5060 Ti
with 1024 context, one session and greedy top-1. Set MUXRT_OPERANDS to
a fresh private file per request. Use each listed question's token IDs
and request one token with its log probability.

The offline run used Torch 2.14.0+cu130 with reduced precision BF16
matrix reductions disabled. We called hybrid_export.capture at capacity
1024, from_export and lower in memory, moved the bound weights to CUDA
and called hybrid_replay.replay for each capture. The plan digests match
the [paired checkpoint manifests](../../paired-checkpoints/). The archives
retain per-layer counts, total elements and maximum absolute differences,
plus capture hashes and responses. Raw model tensors are excluded.

With AxonMill on the module path, run `bash recheck.sh MUXRT_ROOT QUESTIONS`
here. It reproduces the rejected trial, verifies the sampled question sets,
matches token IDs and log probabilities to uninstrumented captures and
recomputes the table from layer records. The 4B question set comes from
the [existing full-panel control](../paired-scores/report.json).
