# BF16 reduction replay on two graph checkpoints

Both alternatives failed the two-panel screen on 24 December 2026.
Do not ship either configuration. All comparisons used one RTX 5060 Ti
16 GiB with Qwen3.5 text checkpoints, BF16 weights and KV, FP32 recurrent
state and one greedy session with 1,024 positions. No pruning, speculative
decoding or prefix reuse. These are untimed Torch Export diagnostics.

## Answer retention

Each cell shows development / holdout out of 384 MMLU-Pro questions each.
Required losses count correct answers from the original eager model,
archived Hyperflare peers, earlier controls and the existing graph path
that the candidate missed. Each ID counts once. The comparison uses the
[2B report](../../alternating-panels/ax2.json) and [4B retest](../../activation-window/ax4.json).

| Model | Worker | Correct | Newly lost vs existing graph | Required losses |
|---|---|---:|---:|---:|
| 2B | Existing | 136 / 144 | — | 0 / 5 |
| 2B | Reduced | 133 / 144 | 3 / 1 | 3 / 5 |
| 2B | Isolated | 132 / 145 | 4 / 0 | 4 / 4 |
| 4B | Existing | 190 / 201 | — | 3 / 1 |
| 4B | Reduced | 189 / 201 | 3 / 0 | 4 / 1 |
| 4B | Isolated | 189 / 204 | 3 / 0 | 4 / 0 |

Reduced permits BF16 partial reductions via cuBLAS with 4 MiB workspace
and bypasses the zero-workspace Lt plan. Isolated also separates control
and feed-forward projections, uses matrix tails and disables the aligned
block scan. It changes multiple execution decisions together. Its score
cannot isolate the effect of any one change. The 4B isolated run recovered
531 on holdout but lost 411, 8920 and 10802 against the existing graph on
development. Neither alternative improves the total number of required
losses across both models and panels.

## First mixer

We sampled the first 16 single-window development prompts in each length
class. The table gives the pooled L2 norm of output differences divided
by the native output norm. Both sides use the same native normalized
input. Only the middle column changes the eager reference math mode.
That column is diagnostic and has no effect on the acceptance reference.

| Model | Length divisible by 16 | Existing vs eager | Existing vs full reduction | Reduced vs eager |
|---|---|---:|---:|---:|
| 2B | No | 0.260% | 0.016% | 0.063% |
| 2B | Yes | 0.342% | 0.284% | 0.301% |
| 4B | No | 0.296% | 0.013% | 0.089% |
| 4B | Yes | 0.280% | 0.165% | 0.190% |

The gate projection and output projection each matched element for
element when replayed locally with full reduction. The recurrence still
differs, especially on the aligned path. The local improvement did not
predict retention. The [report](report.jsonl) includes exact loss IDs.
Each trace metric stores differing elements, element count, squared error
and squared native norm. Raw activations and weights are excluded.

## Reproduction

Run `bash check.sh MUXRT_ROOT | diff - report.jsonl` with pipefail enabled.
Use [MuxRT 73bcd188](https://github.com/WarpFoundry/MuxRT/tree/73bcd188/replays/evidence/graph-checkpoint/hyperflare-bf16/)
for the recorded inputs and controls. For fresh captures use the same
two Torch Export checkpoints and question builder as [last rows](../last-rows/).
Use AxonMill 3dd7f47 for export with Torch 2.14.0+cu130, Transformers
5.25.1 and the a61f45d6 host. Apply each patch in order with
`patch -p1 --fuzz=0` in a disposable MuxRT checkout. Rebuild into
separate runtime copies with `MUXRT_HYBRID_ARCH=sm_120 bash extensions/hybrid-cuda/build.sh RUNTIME/plugins`.

1. Apply trace.patch. Set NVCC_PREPEND_FLAGS=-DMUXRT_CAPTURE_OPERANDS
   during compilation. The modified diagnostic format only supports
   single-grant samples with a linear first block and paired controls.
2. Add reduced.patch and rebuild with the same flag. For both diagnostic
   builds, import the checkpoint with context 1024 and one session.
   Use the following selection and run the resulting prompts in one
   process with MUXRT_LAST_ROWS set to a fresh private file. Use the
   stream invocation in final-scalar-row/score.sh with only probe.json
   as input and expect 32 responses.
3. Add isolated.patch and rebuild without the capture flag. For reduced
   and isolated, run final-scalar-row/score.sh on the complete two panels
   with no trace variables set. Save as SIZE.MODE.gz. See [hashes](workers.sha256).

From the AxonMill root with the graph dependencies installed, run

```sh
jq -c '{rows:([.rows[]|select((.tokens|length)<=512)]|group_by((.tokens|length)%16==0)|map(.[:16])|add)}' questions.json >probe.json
PYTHONPATH=. python evidence/precision-interactions/reduction-replay/probe.py \
    "$CHECKPOINT" "$BASE/direct-2b-4b/checkpoint$SIZE.sha256" probe.json "$TRACE"
```

For the existing trace, save the default output as SIZE.default.gz and
the output with `--full` as SIZE.metrics.gz. For the reduced trace save
the default as SIZE.cand.metrics.gz. Compress each JSON with gzip -n.
