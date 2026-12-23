# Check a fixed pair on unseen question IDs

Run `bash recheck.sh MUXRT_CHECKOUT QUESTIONS_JSON HOLDOUT_JSON` with
the AxonMill CLI on PATH. Use the [Rust question builder](https://github.com/WarpFoundry/MuxRT/tree/529a7612/replays/benchmarks/decoder_panel/questions/)
and the archived [captures](https://github.com/WarpFoundry/MuxRT/tree/529a7612/replays/evidence/graph-checkpoint/hyperflare-bf16/holdout-5ea78f6a/).
The script verifies two negative results. It uses Hyperflare 0.7.8 on
the development questions only. The additional panel compares the graph
pair with the original model and a direct MuxRT import.

| Policy | Correct / 384 | Lost vs original | Lost vs direct |
|---|---:|---:|---:|
| [2B matrix](2.json) | 144 | 5 | 2 |
| [4B mixer-matrix](4.json) | 201 | 1 | 0 |

Both frontends agreed on every answer and score. Neither policy qualifies
for replay. An additional correct answer cannot cancel a missed answer.
