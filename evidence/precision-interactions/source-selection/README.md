# Source retention during policy selection

We replayed the 384 development questions with the original BF16
[predictions](../../alternating-panels/) and the archived
[MuxRT captures](https://github.com/WarpFoundry/MuxRT/tree/0562ccdc/replays/evidence/graph-checkpoint/hyperflare-bf16).
This reuses two Hyperflare references and one scalar control per model.
The [summary](summary.jsonl) lists the six native policies followed by
the paired comparison for 2B, then the same two screens for 4B.
Each loss counts one previously correct answer.

| Size | Screen | Original correct | Missed by every run including scalar |
|---|---|---:|---|
| 2B | Six native policies | 133 | None |
| 2B | Native FFN and graph matrix pairs | 133 | None |
| 4B | Six native policies | 189 | 11059 |
| 4B | Native and graph mixer-matrix pairs | 189 | 2479, 11059 |

Both 4B graph imports scored 190. The earlier comparison found a loss
on 11095 against Hyperflare. Adding the original source exposed two more
losses, 2479 and 11059. None of these 4B choices can recover all source
answers by changing only the choice among the measured schedules.
On 2B the source exposed a loss on 203 for scalar, GQA and mixer tails.
Graph matrix retained all required development answers but still failed
reference repeatability and the [independent evaluation](../../alternating-panels/).
No policy advanced. We did not measure new GPU timings or tune on holdout.

Run `bash recheck.sh MUXRT_ROOT QUESTIONS_JSON` with the MuxRT checkout
above and the frozen development panel. The script checks the original
checkpoint manifest digest and compares the four reports byte for byte.
