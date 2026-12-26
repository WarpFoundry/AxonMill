# Measure and deliver native decoder layouts

Use this optional build step when a MuxRT worker offers multiple equivalent
resident weight layouts. Start with a local checkpoint, including the output
of [hybrid-bundle](hybrid.md) if its worker advertises these offers. Use the
same GPU and native runtime as the serving machine. The command uses the
standard library and the native MuxRT CLI. No graph extra is required.

## Build

Use a trusted MuxRT checkout at [ad377abe](https://github.com/WarpFoundry/MuxRT/commit/ad377abe)
or later with a matching hybrid worker. Supply a JSON panel with
`{"samples":[{"prompt":[1,2,3]}]}` using token IDs from the checkpoint's
tokenizer. Select representative prompts and lengths.

```sh
axonmill native-profiles "$CHECKPOINT" bundle --muxrt "$MUXRT" \
  --panel panel.json --context 1024 --tokens 12 --emit-calibration
```

The output directory must be new. The bundle contains one package with model
files and the native worker, a MuxRT deployment and a measurement report
(`profiles.json`). The report records worker and checkpoint file hashes, layout
IDs, generated ID digests, individual warm times and medians. The default
copies linked files once. With `--reference` the bundle keeps absolute links
and the source must remain in place. Each active profile still needs its
own device residency.

- **Base** removes optional layouts. **Wide** preserves all offers. Repeat
  `--cap-mib N` for additional candidates using only offers whose extra
  device memory fits N MiB. The cap excludes mandatory model memory.
  MuxRT selects a compatible layout on the actual device. Redundant or
  unresolved candidates fail before publication.
- The builder compares pinned runs using one session, one warmup and five
  measured requests per plan per prompt. It verifies identical greedy token
  sequences and then checks one unpinned decision against the lowest median
  worker time, allowing 1 µs for rounding. A mismatch aborts publication.
- If parallel residency exceeds the card's budget, replace
  `--emit-calibration` with `--single`. The builder loads each plan separately
  and keeps only one in `deploy.json`. A candidate must match every tested
  output and have no higher median on any prompt than base. Lowest summed
  median wins among eligible profiles. No online comparison runs in this mode.

## Run without AxonMill

For online selection, `--emit-calibration` writes pinned requests containing
the **input tokens** and device-specific plan IDs. Use only prompts suitable
for storage. Keep the file private and regenerate it if placement or model
identity changes. On the same device, after moving the bundle to its final
path, run the following with a private cache directory.

```sh
export MUXRT_TIMING_CACHE=1
export MUXRT_CACHE="$HOME/.cache/muxrt"
"$MUXRT" run bundle/deploy.json <bundle/calibration.jsonl >calibration-replies.jsonl
jq -se 'length>0 and all(.[];has("ok"))' calibration-replies.jsonl
"$MUXRT" run bundle/deploy.json <requests.jsonl
```

For `--single` just run the final command. Normal JSONL requests specify the
model name from `profiles.json`, task `generate`, and an input with
`input_ids` and `max_new_tokens`. Omit `plan` for automatic selection.
The native scheduler can restore recent costs for ten minutes. It compares
only matched input lengths and output budgets with sufficient observations
on all candidates. Without calibration, fresh measurements or matching
hardware, the original step-based order can apply. A changed runtime or
device requires fresh verification. These probes do not qualify task
accuracy or establish multi-request throughput.

See [measured cases](../evidence/native-profiles/README.md).
