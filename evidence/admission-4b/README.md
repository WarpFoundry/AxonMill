# Qwen3.5-4B retest · 24 December 2026

The [same-GPU recordings](https://github.com/WarpFoundry/MuxRT/tree/26c44c17/replays/evidence/graph-checkpoint/hyperflare-bf16/admission-4b-73bcd188/)
used AxonMill de6a135 and the MuxRT 73bcd188 package. Torch Export and
ONNX agreed on both 384-question panels. The [policy report](ax4.json)
rejects graph rounding with mixer-matrix tails.

| Set | Original BF16 | Hyperflare 0.7.8 | MuxRT | Lost vs original | Lost vs Hyperflare | Latency checks passed |
|---|---:|---:|---:|---|---|---:|
| Development | 189 | 189 | 190 | 2479, 11059 | 11095 | 24/24 |
| Holdout | 201 | 200 | 201 | 531 | None | 24/24 |

Correct totals show the new comparison. Retention also includes six
previous development references and four previous holdout references.
The scalar development and direct holdout controls add no other losses.
Only the adjacent reference sets the timing target. At 512 input tokens
MuxRT saved 1.17–2.52 ms to first token and decoded 13.5–13.8% faster
on holdout. Hyperflare scores varied between processes on both sets.

Run `bash recheck.sh MUXRT_ROOT PANELS_DIR` here with MuxRT 26c44c17
and the same [two question panels](../alternating-panels/). The script
returns zero when the CLI rejects the policy and reproduces the report.
