# Terminal activations on two frozen BF16 panels

On 24 December 2026 we passed the final normalized MuxRT activation
through the original checkpoint's BF16 output head. The head picked
the same first token as MuxRT for all 1,536 prompts. Running the whole
original model instead changed 19 choices on 2B and 13 on 4B. This
localizes these disagreements to the inputs to the classifier.
The first observed difference for every prompt was the first mixer
output. This alone does not identify the operation responsible for a
wrong answer. Earlier token positions were not sampled.

| Qwen3.5 | First mixer | Middle block input | Classifier input | Changed vs original model (dev / holdout) | Changed vs MuxRT after applying original head |
|---|---:|---:|---:|---:|---:|
| 2B | 0.264% | 2.021% | 1.630% | 4 / 15 | 0 / 0 |
| 4B | 0.316% | 1.718% | 1.756% | 10 / 3 | 0 / 0 |

Each percentage is the L2 norm of native minus source divided by the
source L2 norm, pooled over the final positions of all 768 prompts.
The middle inputs are blocks 12 and 16 respectively (zero-based).
The traces check both BF16 residual additions against every subsequent
block input. The source run uses the original eager implementation with
no cache. Its choices match the archived originals. The captures used
an RTX 5060 Ti 16 GiB, BF16 weights and KV, FP32 recurrent state and a
single greedy request with a 1,024-token context. These untimed runs
do not qualify a release. The previous losses remain.

## Reproduction

Run `bash check.sh MUXRT_ROOT` here to recompute the table from the
two compressed reports, the original choices and the archived native
outputs. Use [MuxRT 4c51f3ea](https://github.com/WarpFoundry/MuxRT/tree/4c51f3ea)
with the 5ea78f6a host. Follow the paired-ranks instructions under
`replays/evidence/graph-checkpoint/hyperflare-bf16` for the two frozen
Torch Export checkpoints and the development and holdout input files.
Use MUXRT_CAPTURE_OPERANDS in place of MUXRT_CAPTURE_RANKS. The sm_120
diagnostic worker SHA-256 was
`706dc7dd09bd159c0fa84e51b86201b5db962e5332c2d51af9705f298e6b6623`.

For fresh traces use absolute paths. BASE is the hyperflare-bf16 directory.
HOST is the diagnostic muxrt executable. GRAPHS contains 2/pt2 and 4/pt2.
MODELS contains the original Qwen3.5 directories. Set PANELS to the Rust
builder's output directory. Run from the AxonMill root with Torch
2.14.0+cu130 and Transformers 5.25.1. No raw activations are published.

```sh
set -euo pipefail
private=$(mktemp -d)
trap 'find "$private" -depth -delete' EXIT
for n in 2 4; do
    MUXRT_LAST_ROWS="$private/$n.rows" bash "$BASE/final-scalar-row/score.sh" \
        "$HOST" "$GRAPHS/$n/pt2" "$PANELS" >"$private/$n.gz"
    cmp "$private/$n.gz" "$BASE/paired-ranks/$n.json.gz"
    python -m axonmill.compilers.last_rows "$MODELS/Qwen3.5-${n}B" \
        "$BASE/direct-2b-4b/checkpoint$n.sha256" "$private/$n.rows" \
        "$PANELS"/{questions,holdout}.json >"$private/$n.report"
    gzip -dc "evidence/precision-interactions/last-rows/$n.json.gz" | diff - "$private/$n.report"
done
```
