# Replaying the terminal block on SM120

We replayed 24 CUDA operand captures from
[MuxRT df3cfcbb](https://github.com/WarpFoundry/MuxRT/tree/df3cfcbb)
on an RTX 5060 Ti (16 GiB) on 24 December 2026. The 0.2.0 host came
from the 5ea78f6a runtime archive. Each run used one greedy session,
BF16 weights and KV, FP32 recurrent state and a 1,024-token context.
The 2B and 4B lowered checkpoint files matched the
[archived imports](https://github.com/WarpFoundry/MuxRT/tree/df3cfcbb/replays/evidence/graph-checkpoint/hyperflare-bf16/fresh-panels-5ea78f6a)
by SHA-256. We did not use task answers to select inputs.

## What failed

The previous reader expected all 13 final queries for a 13-token
prompt. The new scalar path records only one. It also treated the
execution setting `rounding=graph` as a weight name. We reproduced both
reader failures. Replay now checks the first trimmed tensor and uses
the observed count for the rest of the final block. The 2B matrix plan
still requires 13 rows. Both paths require 16 rows at lengths 16 and 128.
All 20 standard captures matched the production worker's token and score.
The four diagnostic runs have a different recurrence and separate outputs.

## Local differences

Each offline operation received its measured native inputs. The table
counts BF16 elements of gated delta output that differed from the graph
reference across all layers. Local error counts do not measure accuracy.

| Size | Rows | Tiled | Sequential | Compared elements | Tiled / sequential / source token |
|---|---:|---:|---:|---:|---|
| 2B | 16 | 307,303 | 136 | 589,824 | 13 / 13 / 13 |
| 2B | 128 | 2,331,884 | 1,498 | 4,718,592 | 220 / 11 / 11 |
| 4B | 16 | 796,359 | 315 | 1,572,864 | 220 / 220 / 220 |
| 4B | 128 | 6,130,615 | 3,886 | 12,582,912 | 220 / 220 / 220 |

The 2B source had a tie at 128 rows. The different token shows why
changing numerical plans needs a full replay. The other three examples
retained their first tokens. At 127 rows, where the standard worker
already uses sequential recurrence, the counts were 1,484 of 4,681,728
on 2B and 3,770 of 12,484,608 on 4B. These are different inputs.
Only the 16- and 128-row comparisons above isolate the schedule change.

## Cost of sequential recurrence

The table shows GPU time through greedy token selection in milliseconds.
These measurements exclude service overhead. No external engine ran in
this experiment. Each row uses 16 paired observations. The last column
takes the median of paired differences before rounding.

| Size | Input tokens | Tiled | Sequential | Added ms |
|---|---:|---:|---:|---:|
| 2B | 16 | 9.70 | 9.79 | +0.09 |
| 2B | 128 | 11.33 | 13.06 | +1.73 |
| 2B | 512 | 35.28 | 37.73 | +2.44 |
| 4B | 16 | 22.75 | 23.11 | +0.35 |
| 4B | 128 | 27.21 | 29.06 | +1.84 |
| 4B | 512 | 82.30 | 88.46 | +6.14 |

Sequential execution added time at every length. At 512 tokens the
penalties exceed the observed first-token savings in the archived
Hyperflare comparison. The protocols differ, so we cannot derive a new
service TTFT from these numbers. We kept the production schedule.
One 2B prompt at 128 tokens changed its choice in both orders.

## Reproduction

Run `bash verify.sh` and `bash times.sh` here to check the archived
records. For new captures use the linked MuxRT revision with CUDA 13
and cuBLAS. Follow `extensions/hybrid-cuda/check-operands.sh` to build
plain and MUXRT_CAPTURE_OPERANDS workers. Set MUXRT_LOCAL_STORAGE to
reference and use a private MUXRT_CACHE. For the diagnostic workers
only, set aligned_scan to false in extensions/hybrid-cuda/worker.cu
in place of the aligned_device assignment and rebuild both variants.

Use the BF16 Qwen3.5 text checkpoints with AxonMill hybrid-bundle,
--paired and --capacity 1024. For 2B and 4B use --graph-rounding and
--prefill-tail matrix or mixer-matrix respectively. Use the pt2 import.
The 0.8B fixtures cover the default, graph rounding with mixer-matrix,
and a synthetic swap of the last two blocks to exercise a terminal delta
block. Exclude that synthetic model from performance comparisons.

Take prefixes of samples[8].prompt in MuxRT's
`replays/evidence/graph-checkpoint/hyperflare-baseline/samples.json`.
Use one fresh stream process per prefix with --reuse, max_new_tokens
set to one and return_logprobs enabled. Set MUXRT_OPERANDS to an
absolute trace path for the probe. Compare plain and probe responses
before replaying traces from the AxonMill root.

```sh
python -m axonmill.compilers.hybrid_replay CHECKPOINT TRACES/{13,16,127,128}.bin
here=evidence/precision-interactions/final-rows
PYTHONPATH=. python "$here/control.py" SIZE ORIGINAL_MODEL CHECKPOINT_MANIFEST SAMPLES
bash "$here/time.sh" TILED_HOST SEQUENTIAL_HOST CHECKPOINT SAMPLES NEW_DIRECTORY
```

Use just 16 and 128 for sequential traces. SIZE is 2 or 4. Use the
matching checkpoint manifest in MuxRT's hyperflare-bf16/direct-2b-4b.
Timing uses ten 512-token prompts cropped to each length, two warmups
per length, and process order tiled, sequential, sequential, tiled.
The archive retains derived reports and omits binary operand traces.
