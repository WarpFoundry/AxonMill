# Screening one worker across multiple checkpoints

Neither change retained all peer answers. Even allowing the control and
both alternatives to supply different answers per row would leave one
required question on 2B and two on 4B with no correct choice. That count
is a diagnostic lower bound only. The evaluator rejects a worker on any
checkpoint loss and never constructs a per-question routing table.

| Worker | Qwen3.5 | Correct / 384 | Lost vs native | Lost vs Hyperflare |
|---|---|---:|---:|---:|
| Sequential recurrence | 0.8B | 109 | 0 | 0 |
| Sequential recurrence | 2B | 131 | 0 | 2 |
| Sequential recurrence | 4B | 186 | 0 | 4 |
| Matrix projections | 0.8B | 106 | 4 | 3 |
| Matrix projections | 2B | 130 | 4 | 3 |
| Matrix projections | 4B | 189 | 0 | 2 |

The archived peer selected the same IDs in both orders. Its log
probabilities changed on one 2B prompt and two 4B prompts. The inputs
were 585, 640 and 578 tokens long. The control's lost answers on the two
larger checkpoints were all on shorter prompts (91–212 tokens). The
observed peer drift cannot account for those missed answers. The 0.8B
reference here contains only one order. See [results](summary.json).

## Reproduce

Use MuxRT 43c7f183, the decoder runtime from 10066887, and the
[original inputs and GPU](https://github.com/WarpFoundry/MuxRT/tree/43c7f183/replays/evidence/graph-checkpoint/hyperflare-bf16/resident-views).
Apply [seq.patch](seq.patch) or [matrix.patch](matrix.patch) separately to
a clean tree. Use the [parent build and capture procedure](../).
The first variant bypasses the tiled recurrence. The second uses one
matrix product across incomplete prefill tiles and the existing matrix
reduction for single residual rows. Both leave greedy selection alone.
These are experimental patches. Neither was merged into the runtime.

Each capture used a fresh single-session worker, BF16, 1024 positions,
the original sharded checkpoint and one forward pass over 384 prompts.
No labels were sent to the worker. We verified the imported worker bytes
and checked source files against the archived SHA-256 manifests. The
checkpoint field hashes the exact manifest used to bind each capture.
The checker also enforces the same candidate binary across sizes. The
control and peer are historical. These tests do not measure latency or
qualify a release.

Run in this directory with the current AxonMill installed, Bash and jq.
The checker reports all failures before exiting 1 for this dataset.

```sh
rc=0
bash recheck.sh "$MUXRT_CHECKOUT" "$QUESTIONS" >result.json || rc=$?
test "$rc" = 1 && cmp result.json summary.json
```
