# Alternating reference check

With the AxonMill CLI installed, run `bash recheck.sh MUXRT_CHECKOUT QUESTIONS_JSON`
using [MuxRT 5ea78f6a](https://github.com/WarpFoundry/MuxRT/tree/5ea78f6a/replays/evidence/graph-checkpoint/hyperflare-bf16/process-alternation/).
This replays the failed screen with the original Qwen3.5-0.8B captures.

Each import matched or beat its adjacent Hyperflare 0.7.8 process in all
12 service latency comparisons on an RTX 5060 Ti. Both retained all
correct choices from the direct control, both new reference processes
and the additional reference capture. MuxRT reproduced every choice
and score. The reference scores changed on question 4896 in the first
process and on 4896 and 4832 in the second. [The screen](report.json)
returned an empty replay list. The separate MuxRT check covers 91
earlier quality files and the alternating-request protocol.
