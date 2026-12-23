# Paired graph and native rounding checks

AxonMill 126b86d evaluated both imports per policy against two archived
Hyperflare 0.7.8 captures and a scalar MuxRT control. Run
`bash recheck.sh MUXRT_CHECKOUT QUESTIONS_JSON` with that CLI on PATH.
The script expects the screen to reject both sizes and compares the reports
byte for byte. The panel contains 384 development questions.

| Size | Graph policy | Correct | Lost vs control | Lost vs either peer | Latency checks passed |
|---|---|---:|---:|---:|---:|
| [2B](2.json) | matrix | 136 | 0 | 0 | 24/24 |
| [4B](4.json) | mixer-matrix | 190 | 0 | 1 | 24/24 |

PT2 and ONNX agreed within each pair. Both sizes still have peer score
drift. On 4B the graph policy also missed question 11095. The 2B pair
is new. The 4B pair and both native pairs reuse existing captures.
See the [MuxRT measurements](https://github.com/WarpFoundry/MuxRT/tree/main/replays/evidence/graph-checkpoint/hyperflare-bf16/rounding-pairs/).
