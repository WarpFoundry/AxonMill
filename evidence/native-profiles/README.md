# Native layout handoff · 26 December 2026

AxonMill built native deployments for three BF16 Qwen3.5 checkpoints on one
RTX 5060 Ti 16 GiB with driver 595.112.07. We used a release MuxRT host
with the changes in [ad377abe](https://github.com/WarpFoundry/MuxRT/commit/ad377abe)
and a matching hybrid CUDA worker. Each report contains the executable
and model file hashes. Input IDs came from the first three entries in
the [MuxRT panel](https://github.com/WarpFoundry/MuxRT/blob/ad377abe/replays/evidence/graph-checkpoint/hyperflare-baseline/samples.json).
These runs used local checkpoints. They do not repeat Torch Export or ONNX
conversion.

| Report | Input tokens | Base ms | Extra ≤155 MiB ms | Wide ms | Selected |
|---|---:|---:|---:|---:|---|
| [0.8B](triple.json) | 16 | 47.47 | 45.71 | 42.49 | wide |
| 0.8B | 128 | 47.47 | 47.03 | 43.57 | wide |
| 0.8B | 512 | 58.00 | 57.81 | 54.51 | wide |
| [2B](ref2.json) | 16 | 109.85 | — | 94.84 | wide |
| 2B | 128 | 111.74 | — | 96.52 | wide |
| 2B | 512 | 136.63 | — | 120.91 | wide |
| [4B](single4.json) | 16 | 263.39 | — | 221.86 | wide |
| 4B | 128 | 268.32 | — | 226.97 | wide |
| 4B | 512 | 327.32 | — | 283.27 | wide |

Each cell summarizes five warm worker durations for one greedy request
producing 12 tokens. The base and wide layouts did not jointly fit for
4B. That attempt returned exit code 2 without publishing a directory.
The reported 4B run tested the layouts sequentially and deployed one.
The smaller models exercised online selection. The 0.8B package copied
all files. The two larger packages retained local checkpoint links.

After moving the output directories, we replayed 54 pinned requests on
0.8B and 36 on 2B with a fresh native timing cache. We then launched one
fresh MuxRT process per input length and checkpoint, without a requested
plan. All nine used wide. All 99 post-move token sequences matched the
corresponding build-time SHA-256 of the JSON token array. This test checks
a small panel for equality across layouts. It does not establish accuracy
on unseen prompts or relative speed against another engine.

## Reproduce

Follow [native profile setup](../../docs/native-profiles.md). Set
`MUXRT` to the binary and `MUXRT_ROOT` to its source checkout.

```sh
jq '.samples |= .[:3]' "$MUXRT_ROOT/replays/evidence/graph-checkpoint/hyperflare-baseline/samples.json" > panel.json
axonmill native-profiles ~/models/Qwen3.5-0.8B triple --muxrt "$MUXRT" --panel panel.json --emit-calibration --cap-mib 155
axonmill native-profiles ~/models/Qwen3.5-2B ref2 --muxrt "$MUXRT" --panel panel.json --reference --emit-calibration
axonmill native-profiles ~/models/Qwen3.5-4B single4 --muxrt "$MUXRT" --panel panel.json --reference --single
```
