# Reading the results

For runtime numbers, see [full measurements](measurements.md) or [中文实测](measurements.zh-CN.md). The [latest 4B comparison](../evidence/admission-4b/) passed the latency checks and failed answer retention. The [selection screen](../evidence/precision-interactions/source-selection/) checks the original model before advancing a candidate.

| Question | Evidence |
|---|---|
| Did both frontends produce a usable checkpoint? | [Joint verification](https://github.com/WarpFoundry/AxonMill/tree/main/evidence/qualified-0.1.0) |
| Did an optimization improve a specific plan? | [Candidate measurements and limitations](https://github.com/WarpFoundry/AxonMill/blob/main/evidence/README.md) |
| Did the installed graph policies retain earlier correct answers? | [2B and 4B replay](../evidence/precision-interactions/installed-graphs-5ea78f6a/) |
| Did the runtime retain answers and meet both latency targets? | [MuxRT comparisons](https://github.com/WarpFoundry/MuxRT/blob/main/docs/benchmarks.md) |

Keep the source checkpoint, tokenizer, capacity, precision, GPU and workload
fixed when comparing plans. Save graph digests and test the exported model
against direct loading before comparing to a different engine. The 2B and 4B
direct runs missed the peer targets. They do not isolate export overhead.

## Keeping evaluation prompts separate

Pass `--development-source development-source.json` to `axonmill hybrid-screen`
for policy, paired or alternating comparisons. Use predictions from the
original BF16 checkpoint on the selection panel. The screen rejects a plan
if any capture loses a source answer, even when both reference engines
missed it too. For policy and pair screens, `shared_source_losses` lists
questions missed by every capture including the scalar control. An empty
intersection does not mean any single plan passed. See the
[replayed policy screens](../evidence/precision-interactions/source-selection/).

Use the [native panel builder](https://github.com/WarpFoundry/MuxRT/tree/34273e6b/replays/benchmarks/decoder_panel/questions)
to reconstruct the Qwen3.5 inputs. In the AxonMill graph environment run

```sh
python -m axonmill.compilers.source_panel "$CHECKPOINT" new-inputs/holdout.json \
    "$CHECKPOINT_MANIFEST" --disjoint-from new-inputs/questions.json > source.json
```

The manifest contains one SHA-256 and relative filename per line for the
configuration, tokenizer, index and weight files. Use the original manifest
for the checkpoint to preserve its digest. Repeat `--disjoint-from` for
additional selection panels with the same dataset and tokenizer. Before
loading weights, AxonMill checks for shared question IDs and identical
token sequences. It records the supplied files' SHA-256 digests in the
result. This check cannot detect paraphrases or training data overlap.

After selecting one pair, append
`--holdout QUESTIONS SOURCE DIRECT BUILD PT2 ONNX` to its
`axonmill hybrid-screen` command. The six inputs come from the additional
panel. Use source_panel predictions, the sequential direct control and
the graph build manifest with both capture digests. The selected configuration,
weights and tokenizer must stay fixed. Holdout failures remove the pair from
the replay list. Success cannot reverse a development rejection or replace a
live peer comparison. See the [2B and 4B replay](../evidence/precision-interactions/holdout-5ea78f6a/).
