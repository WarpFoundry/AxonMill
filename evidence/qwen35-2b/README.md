# Qwen3.5-2B export verification

On 2026-12-23 the installed 0.1.0 wheel exported the BF16 text component
with Torch 2.14.0, Transformers 5.25.1 and ONNX 1.24.0. Use the same
[installation steps](../../README.md#quick-start) with the 2B checkpoint.

```sh
axonmill hybrid-bundle "$HOME/models/Qwen3.5-2B" verified --capacity 1024 > build.json
```

The [manifest](manifest.json) identifies the two graph files and the
resulting native checkpoint. On one RTX 5060 Ti, MuxRT 0.2.0 answered
the same 131 of 384 questions as its direct import. All 384 choices and
log probabilities matched, as did 480 generated IDs and log probabilities.
Both chat paths returned Paris for the capital of France.

See the [runtime replay](https://github.com/WarpFoundry/MuxRT/tree/main/replays/evidence/graph-checkpoint/hyperflare-bf16/stage-replay)
for the captured outputs and verification script. The direct 2B comparison
lost two answers that Hyperflare got right. Export equivalence alone does
not establish external parity.
