# Replaying paired peer scores during worker selection

The [seven-run study](https://github.com/WarpFoundry/MuxRT/tree/47be4d4e/replays/evidence/graph-checkpoint/hyperflare-bf16/scheduler-policies)
ended with a paired quality trace for Qwen3.5-0.8B. Passing that trace
directly to AxonMill preserves the peer score change on question 4896.
The older forward-only records still contribute all correct answers to
the required set. Only the final quality run enters the comparison.
The six diagnostic runs do not qualify as quality traces.

We also tested a shared SM120 schedule on 24 December 2026. It uses
matrix projections for partial prefill groups, sequential recurrence
and fused rounding independent of the query head grouping. We used
one RTX 5060 Ti, BF16 weights and KV, 1024 context, greedy decoding
and one session. Each size ran all 384 questions in both orders with
one binary. The control is the [previous default capture](../cuda-shortlist/).
The 2B and 4B comparisons reuse archived independent peer runs.
There are no new service latency claims.

| Size | Control correct | Trial correct | Lost control | Lost current peer | Lost across peers | Lost source |
|---|---:|---:|---:|---:|---:|---:|
| 0.8B | 109 | 106 | 4 | 3 | 3 | 2 |
| 2B | 131 | 130 | 4 | 2 | 4 | 3 |
| 4B | 185 | 185 | 1 | 3 | 4 | 5 |

Reject this schedule on all three checkpoints. On 2B it recovered
both current peer misses and introduced two others. On 4B unchanged
total accuracy hides a lost control answer. No runtime default changed.

## Reproduction

Use MuxRT 47be4d4e and the installed a61f45d6 host. In a clean source
tree apply [schedule.patch](schedule.patch) with `patch -p1`. Build
`extensions/hybrid-cuda/build.sh` with CUDA 13, cuBLAS and
`MUXRT_HYBRID_ARCH=sm_120`. Use the hybrid worker with
`replays/benchmarks/decoder_panel/capture-worker.sh --cuda` on each
checkpoint. The manifests and reference paths are in [evaluate.sh](evaluate.sh).

To replay the archived captures with AxonMill on the module path, run
`bash evaluate.sh MUXRT_ROOT QUESTIONS >new.json` here. Expect exit 1,
then compare `cmp new.json report.json`. The [report](report.json)
includes separate score drift, answer retention and CUDA target results.
