# Unified BF16 prefill across input lengths

Rejected experiment on an RTX 5060 Ti, December 23, 2026. The same
SM120 worker handled all three checkpoints. It used matrix projections
for incomplete prefill tiles, padded the final recurrent block, rounded
the update gate and normalized head values to BF16, and used a balanced
FP32 sum of squares through width 4096. It used tiled attention with
late normalization for long and short prompts, bypassing the separate
batched path. Rotary frequencies used an explicit reciprocal. The
classifier, greedy choice and input weights stayed unchanged.

| Qwen3.5 | Control / 384 | Candidate / 384 | Lost control | Lost across peers | Lost source |
|---|---:|---:|---:|---:|---:|
| 0.8B | 109 | 104 | 6 | 4 | 0 |
| 2B | 131 | 132 | 2 | 2 | 1 |
| 4B | 185 | 192 | 1 | 1 | 2 |

The candidate recovered all four historical 4B misses, including 11095,
but missed 333, which both peers and the native control answered correctly.
It also missed 11059 against the source. On 0.8B the candidate preserved
every source answer yet lost four peer answers. These outcomes preclude
promotion. Both orders reproduced all candidate choices and scores.

## Absolute difference from Hyperflare in selected-token log probability

Each cell compares the control and candidate on the same subset where
all three chose the same token and the reference score was stable within
the capture. The counts exclude disagreements only for this diagnostic.
Retention above covers all questions. The split at 256 marks eligibility
for batched attention in the control. Several graph decisions changed
together, so the measurements do not isolate a cause.

| Size | Below 256 tokens | Count | At least 256 tokens | Count |
|---|---:|---:|---:|---:|
| 0.8B | 0.03235 → 0.02812 | 285 | 0.03136 → 0.03307 | 65 |
| 2B | 0.03074 → 0.02928 | 301 | 0.02258 → 0.02711 | 66 |
| 4B | 0.02070 → 0.02071 | 300 | 0.01554 → 0.01660 | 67 |

## Reproduce

Use a clean MuxRT 079d8d94 checkout. Apply experiment.patch with
`patch -p1` in a separate copy, then follow the [whole-worker capture
procedure](../whole-prefill/) with the installed 0efcfcf2 host and one
session at context 1024. The native controls are from warp-tiles. The
comparison uses the installed paired 0.8B graphs, both 2B and 4B peer
builds and four additional 2B captures from paired-2b. No live peer or
throughput test ran in this experiment.

With AxonMill on the module path, run from this directory
`bash evaluate.sh MUXRT_DIR QUESTIONS >new.json` then
`cmp new.json report.json`. The evaluation returns 1 for the rejected
worker. A passing comparison reproduces the rejection.
