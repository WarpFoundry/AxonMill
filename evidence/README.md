# AxonMill validation records

Start with [the 4B retest](admission-4b/) for the joint runtime result and [policy selection](precision-interactions/source-selection/) for losses against the original model. The [benchmark guide](../docs/benchmarks.md) explains the difference.

Start with [0.1.0 qualification](qualified-0.1.0/) for the wheel and source
digests, build environment, tests and limitations. [Earlier local runs](local-0.1.0/)
describe another build with the same version number. Compare hashes before
reusing a result.

| Question | Record |
|---|---|
| Can each import use its own timing reference? | [Process alternation](precision-interactions/alternating/) |
| Does graph rounding preserve the answers across both imports? | [Paired policy comparison](precision-interactions/rounding-pairs/) |
| Can separate mixer and feed-forward policies retain every peer answer? | [Stage-specific replay](precision-interactions/stage-tails/) |
| Did both export paths produce a usable 0.8B or 4B checkpoint? | [Export manifests and native fixture](qualified-0.1.0/) |
| Did the additional 2B export reproduce the direct run? | [2B checkpoint manifest](qwen35-2b/) |
| Did the independent frontends generate identical files? | [Paired checkpoints](paired-checkpoints/) |
| Which projection policies preserved the required answers and latency? | [Block policy screen](precision-interactions/block-policies/) |
| Which decoder met the local performance and answer-retention targets? | [MuxRT comparisons](https://github.com/WarpFoundry/MuxRT/tree/main/replays) |
| How are proposals checked? | [External strategies](external-strategies/) and [continuations](decoder-continuations/) |
| Can two execution changes cancel each other? | [BF16 interaction results](precision-interactions/) |

Earlier [kernel trials](fivefold/), [speculation](speculative-precision/)
and [mixed workloads](../docs/experiments.md) are research records.
Their hardware, build and scoring choices belong to each experiment.
