# Qwen3.5-4B retest · 24 December 2026

The [same-GPU recordings](https://github.com/WarpFoundry/MuxRT/tree/96c0bd3e/replays/evidence/graph-checkpoint/hyperflare-bf16/activation-window-4b-4b41dad9/)
used AxonMill 02ae0a1 and the MuxRT 4b41dad9 worker. Torch Export and
ONNX agreed on both 384-question panels. The [policy report](ax4.json)
rejects graph rounding with mixer-matrix tails.

| Set | Original BF16 | Hyperflare 0.7.8 | MuxRT | Lost vs original | Lost vs Hyperflare | Latency checks passed |
|---|---:|---:|---:|---|---|---:|
| Development | 189 | 189 | 190 | 2479, 11059 | 11095 | 24/24 |
| Holdout | 201 | 200 | 201 | 531 | None | 23/24 |

Correct totals show the new comparison. Retention also includes four
previous development references and two previous holdout references.
The scalar development and direct holdout controls add no other losses.
Only the adjacent reference sets the timing target. The second ONNX
holdout round missed the first-token target by 0.17 ms at 512 input
tokens. Hyperflare scores varied between processes on both sets.

Run `bash recheck.sh MUXRT_ROOT PANELS_DIR` here with MuxRT 96c0bd3e
and the same [two question panels](../alternating-panels/). The script
returns zero when the CLI rejects the policy and reproduces the report.
