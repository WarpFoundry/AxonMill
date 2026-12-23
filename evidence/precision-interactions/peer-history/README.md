# Peer history across independent builds

This offline screen uses the Qwen3.5 BF16 [sequential captures](https://github.com/WarpFoundry/MuxRT/tree/7b6470c1/replays/evidence/graph-checkpoint/hyperflare-bf16/staged-residual)
from one RTX 5060 Ti. We compared the previous MuxRT worker with the
updated prefill implementation and retained the correct answers of both
Hyperflare builds.

| Checkpoint | Missed vs rebuilt peer | Missed across both builds | Additional missed ID | Changed native scores or choices |
|---|---:|---:|---:|---:|
| 2B | 2 | 3 | 11012 | 0 |
| 4B | 3 | 4 | 10802 | 0 |

Neither candidate clears the screen. All losses were already present
in the native control. Within each size, both native workers agree on all
384 forward and reverse questions and all 960 timing positions. Both
peer captures have score drift. These are development data.

From the AxonMill root, run
`bash evidence/precision-interactions/peer-history/recheck.sh MUXRT_DIR QUESTIONS`.
The script checks that both rejections reproduce and cross-checks the
lost IDs and current peer drift against the MuxRT report. A successful
script exit verifies that the rejection was reproduced.
