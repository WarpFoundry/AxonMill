# Stage-specific policy replay

Using AxonMill 20e124f on 24 December 2026, we screened the four previous
policies and two new stage settings at each size. The [MuxRT records](https://github.com/WarpFoundry/MuxRT/tree/main/replays/evidence/graph-checkpoint/hyperflare-bf16/stage-tails)
include diagnostic captures of both settings and paired checkpoint captures
of the shortlisted setting for each size. The same policy applied to the
entire panel. Hyperflare timings and correct answers came from the existing
independent deployments.

| Size | Matrix tails in | Correct / 384 | Gained vs scalar | Lost vs scalar | Missed across peer builds |
|---|---|---:|---:|---:|---:|
| [2B](2.json) | Feed-forward projections | 136 | 5 | 0 | 1 |
| [4B](4.json) | Attention and recurrent projections | 189 | 4 | 0 | 1 |

Both graph paths matched the diagnostic outputs, including log probabilities.
Neither size passed. Each still lost a required peer answer and the rebuilt
reference had score drift. A prior 2B diagnostic timing also exceeded the
reference. A full replay requires every capture of a policy to pass.

Run `bash recheck.sh MUXRT_CHECKOUT QUESTIONS_JSON` with AxonMill installed.
The check requires rejection and reproduces both complete reports.
