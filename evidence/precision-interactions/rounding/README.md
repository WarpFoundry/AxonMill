# Cross-checkpoint BF16 rounding screen

On the same 384 questions, the 2B uniform build gained two answers over
the native control, kept every control answer and reduced the mean score
error on common choices. It still lost one Hyperflare answer. On 0.8B it
lost three control answers. Neither policy is eligible for promotion.

| Policy | Size | Correct | Lost control | Lost peer | Common choices | Control error | Candidate error |
|---|---:|---:|---:|---:|---:|---:|---:|
| decay | 0.8B | 105 | 4 | 3 | 352 | .03187 | .03175 |
| decay | 2B | 133 | 1 | 1 | 373 | .02960 | .03007 |
| decay | 4B | 189 | 0 | 2 | 373 | .02019 | .01937 |
| uniform | 0.8B | 107 | 3 | 2 | 352 | .03211 | .03176 |
| uniform | 2B | 133 | 0 | 1 | 373 | .02948 | .02839 |

Error is the mean absolute difference in greedy log probability against
Hyperflare over the same rows within each comparison. The three runs must
agree on the chosen token for that row. This subset varies between policies.
All answer and disagreement counts use the entire panel.

## Capture

Use the [parent procedure](../) and MuxRT 4bfcdaf8 with the original
Qwen3.5 checkpoints. Start with the padded variant. In the hybrid CUDA
worker change the following for the decay build.

- In controls, multiply the logarithmic decay by 1.4426950408889634f
  and round the sigmoid to BF16 for the logarithmic path even on fused
  launches. Leave non-logarithmic updates alone.
- In trials/block.cuh use exp2f for prefix, suffix and interval decay.
  Multiply the lower triangular Gram entry by interval decay before beta.

For uniform, also set the worker's fused flag to false for all head groups.
The 4B configuration already disables that flag, so only the two affected
sizes were rerun. These changes were confined to temporary builds.

Use the original per-size resident-views controls and archived Hyperflare
results from fused-release/run-4/paired/pt2 for 0.8B and direct-2b-4b for
the other two. This single-order diagnostic cannot qualify a release.

With AxonMill installed and jq available, verify the [results](summary.json)
from this directory with Bash and pipefail enabled.

```sh
set -o pipefail
bash recheck.sh /path/to/MuxRT /path/to/questions.json | cmp - summary.json
```
