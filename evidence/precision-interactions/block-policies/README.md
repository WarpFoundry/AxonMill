# Screening the four recorded projection policies

On 24 December 2026 we used the installed `hybrid-screen` command in
a clean Python 3.12 environment without graph dependencies. We replayed
the [ten sequential captures](https://github.com/WarpFoundry/MuxRT/tree/8d30f59a/replays/evidence/graph-checkpoint/hyperflare-bf16/block-policies)
from a single RTX 5060 Ti. No new latency measurements were taken.
Both [2B](2.json) and [4B](4.json) returned an empty replay list.

| Size | Policy | Correct / 384 | Lost vs peer history including current | Lost vs scalar | Slower comparisons / 12 |
|---|---|---:|---:|---:|---:|
| 2B | scalar | 131 | 3 | 0 | 1 |
| 2B | matrix | 130 | 4 | 4 | 1 |
| 2B | delta-matrix | 132 | 3 | 1 | 0 |
| 2B | gqa-matrix | 133 | 2 | 2 | 0 |
| 4B | scalar | 185 | 4 | 0 | 0 |
| 4B | matrix | 189 | 2 | 0 | 0 |
| 4B | delta-matrix | 188 | 3 | 1 | 0 |
| 4B | gqa-matrix | 188 | 3 | 0 | 0 |

Both delta-matrix captures agreed at each size. The two slower comparisons
were the second 512-token first-token medians. The rebuilt peer's scores
also changed on two questions per size. The 4B runs all missed questions
10802 and 11095. No single 2B question was missed by every policy, yet
none of the policies preserved all required answers. Never select
policies by question ID or answer label.

Run `bash recheck.sh MUXRT_CHECKOUT QUESTIONS_JSON` with AxonMill installed.
The script requires rejection of the recorded candidates and exact
reproduction of the reports. Capture provenance and the weight and launch
settings are documented in the linked MuxRT record.
