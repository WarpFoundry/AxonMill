# Offline prefix planning for MuxRT

[From local weights](#build-from-a-local-checkpoint) · [From exported graphs](#build-a-text-runtime-from-exported-graphs) · [Prefill and decode](#separating-prefill-and-decode) · [Hardware calibration](#hardware-calibration-in-decoder-plan-selection) · [Cross-checkpoint checks](#check-multiple-checkpoints)

For a command-oriented introduction, see [decoder planning](decoder.md). See [hybrid export](hybrid.md) for the single-checkpoint workflow.

AxonMill owns dependency analysis, correctness conditions, graph rewrites and offline candidate selection. MuxRT owns execution, device binding, live resource decisions and state. Neither project imports the other's sources. The current integration uses a base package and a JSON file. A generator runs once, outside the serving process.

## Partial split-half rotation

The shared graph uses `partial_rotary(x, cos, sin)` with an explicit
`width` for the full head. The even table width describes the rotated
prefix of each head. The remainder passes through unchanged. Using a
distinct operation prevents older workers from treating the suffix as
additional heads. Full rotations retain their existing representation
and eligibility for private RMS fusion.

The Torch frontend checks both slices, their common source and the final
concatenation. ONNX uses opset 23 RotaryEmbedding with num_heads and
rotary_embedding_dim. Static table construction can omit a write through
a view only when the two slices have identical shape, dtype and bytes.

Run from AxonMill with a matching MuxRT host and graph worker. The optional
checkpoint check observes partial rotations inside the captured CPU forward.
The native GPU runs use independent token fixtures with head widths 8 and
256. Both reports check numerical behavior only.

```sh
python3 -B -m unittest builders.graph.test_partial_rotary
python3 -B -m builders.graph.check_rotary "$HOST" "$WORKER" --checkpoint "$MODEL"
```

## Qualification against Hyperflare inputs

Use the [blocked scan audit](../evidence/blocked-scan/) to separate capture drift from changes introduced by offline planning. This candidate is experimental. Only MuxRT measurements of matched native deployments count toward first-token, decode and accuracy targets.

## Matrix recurrence in the shared IR

A `gated_delta` node consumes query, key, value, decay and gain matrices.
The key width is explicit. Query/key heads can be shared across groups of
value heads. Decay and gain are already activated. The planner protects
each update from prompt-tail elimination and checks its installed FP32
state size and recovery mode independently of KV and filter row windows.

Run `python3 -B -m builders.graph.check_recurrence "$HOST" "$WORKER"`
with the matching CUDA probe on PATH. The test constructs the shared IR
directly and checks full recomputation, incremental generation, rejected
continuations, cancellation and two interleaved sessions against a
separate reference. It does not test extraction from framework graphs.

### Import a recurrent decoder from either graph format

The offline frontends recognize a static forward scan with an FP32
zero matrix per head. Each scan takes token-major BF16 query, key, value,
multiplicative decay and gain. Query and key have the same number of
heads as value. Only the row outputs may escape. The graph must provide
any input normalization, scaling and gate activation before the scan.

The Torch frontend checks the loop body in a serialized higher-order
scan. The ONNX frontend checks the standard Scan body, direction, shapes
and initialization. Both prove the same cast, Einsum, subtraction and
addition dependencies. The ONNX writer emits that body using standard
operators and a zero ConstantOfShape. Unsupported loops, exposed final
state, nonzero starts and reverse scans fail import. An unrolled or
chunked training implementation needs its own equivalence check.

Run from the AxonMill checkout with a matching MuxRT host and worker.
The fixture in `builders/graph/test_scan.py` builds a small token decoder
and an independent ONNX graph. The GPU check also tests the writer's
ONNX round trip with external weights. It compares both serialized
formats against the original computation, then checks the service,
resident SDK, cancellation and replacement across two sessions.

```sh
python3 -B -m unittest builders.graph.test_scan
python3 -B -m builders.graph.check_scan "$HOST" "$WORKER"
```

## Causal convolution history

For static token-major BF16 matrices, both frontends can produce a
`causal_filter` node from a depthwise convolution with no bias, one
output per channel, unit stride and unit dilation. The Torch Export
pattern transposes the matrix, pads by K−1 on both sides, takes the
first T results and transposes back. The ONNX pattern adds a batch
axis, changes to channel-first layout, pads only on the left by K−1,
then reverses the layout changes. ONNX kernel staging is limited to
4 MiB. Both paths store the same BF16 bytes in [K,C] order.

The planner keeps the longest span required by any reader, including
the current row. Full attention on the same producer disables trimming.
Use `ring_history=True` for a bounded allocation when page reuse saves
space. The runtime independently checks the required span before use.

Run the following from the AxonMill checkout with the matching native
host, CUDA probe and graph worker installed. The first check covers
both source formats. The GPU check also runs a separate synthetic
decoder with a filter branch and a full attention branch.

```sh
python3 -B -m unittest builders.graph.test_filter tests.test_prefix_plan
python3 -B -m builders.graph.check_filter "$HOST" "$WORKER"
```

## Attention arithmetic and history

Both causal_sdpa and causal_gqa use the same prefix dependencies and terminal query rules. Their logical graph hashes differ. Preserve the operator when comparing plans. Standard ONNX Attention with default scaling maps to causal_sdpa. The AxonMill exporter marks explicit BF16 steps with node metadata `muxrt.attention.arithmetic=bf16-steps`. Preserve this field through ONNX rewrites. For older unmarked explicit graphs without a separate query scale, export again from the original Torch source and regenerate plans with the updated importer. Existing packaged causal_gqa nodes retain their previous behavior.

## Text assets in composite checkpoints

When config.json contains a text_config object, the decoder uses that
vocabulary for both EOS validation and graph output width. The generation
configuration overrides the text EOS value, with the root EOS as fallback.
The local Qwen3.5-0.8B checkpoint resolves vocabulary 248320 and EOS 248044.
The 528-row full forward still fails during lowering at a reshape outside
the supported attention pattern. Asset validation alone does not establish
support for recurrent or mixed-attention execution.

## Build a text runtime from exported graphs

Use one trusted BF16 greedy decoder graph or a pair and the matching tokenizer.
For one file, omit `--peer-graph decoder.pt2` below and supply either
format with `--graph`. The builder reinspects the same source after planning,
including any external tensors. Its `decoder-source-only-v1` receipt records
one format and cannot be used to restore a verified pair.
Keep any ONNX external data beside the graph at its declared relative
path. Either format can be primary. The selected graph importers run in
the build environment. The model class and original checkpoint weights
are unnecessary for this path.

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" \
  --graph decoder.onnx --peer-graph decoder.pt2 --text-assets "$ASSETS" \
  --fast-decode --bundle-runtime --output decoder
decoder/bin/muxrt generate decoder "The capital of France is" 12
```

ASSETS contains tokenizer.json and config.json with vocab_size and
eos_token_id. Supply generation_config.json when it overrides EOS IDs.
With a pair, the importer checks graph and weight identity across formats. AxonMill
checks vocabulary width and binds the tokenizer digest to the manifest.
A matching vocabulary size alone cannot prove that the tokenizer maps
each token correctly. Use the tokenizer from the exporting model.

Capacity comes from the supplied graphs. Keep the source files outside
the deployment. The optimizer builds a fresh plan for the installed
worker and accepts the same auto-tuning options. Previous measurements
do not transfer across worker changes. To audit against original
safetensors too, use the full local checkpoint as ASSETS and add
`--audit-weights`. Release qualification still requires the audited
checkpoint and two independent imports. The checkpoint restoration
command expects ONNX-first measured checkpoint exports.

## Build from a local checkpoint

The portable optimizer can export and import a matched decoder pair in a
single invocation. Use a trusted local BF16 checkpoint compatible with
the [forward capture contract](#capturing-a-local-forward). Install a matching MuxRT graph runtime and
decoder builder on the build machine. The export child runs in the active
Python environment with isolated imports. It needs PyTorch, Transformers,
safetensors, NumPy and ONNX. The optimizer releases that process before
running MuxRT imports.

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --checkpoint "$CHECKPOINT" \
  --capacity 64 --prefill-rows 16 --batch-size 2 --max-sessions 3 --output "$PAIR"
```

Choose a positive context capacity. The example reserves three session
slots with up to two requests per step. For a single session omit both
batch options. Existing planning and external strategy options still apply.
The exporter checks its BF16 forward against the original model on a
deterministic input. Both formats must then pass the same paired import
checks as `--graph` with `--peer-graph`. The output directory must be new.
It contains pair.json and independent onnx and pt2 deployments. Run either
with MuxRT alone. Add `--keep-exports` to retain the original graphs and
external weight files in `$PAIR/exports` for graph_release replay.
Otherwise intermediate exports are discarded.

### Capturing a local forward

AxonMill captures the original evaluation call with `torch.export` and
identifies supported subgraphs from ATen edges, shapes, dtypes and constants.
The checkpoint path loads locally available Transformers implementations.
Use `decoder-v1 --checkpoint ... --attention sdpa` to capture PyTorch
scaled dot product attention. The default remains `eager`. This controls
capture only. Both formats use the same native MuxRT attention and KV
management at deployment. SDPA requires the default scale, no dropout
and either implicit causality or a static full lower triangular boolean
mask. Export checks every logit against the CPU source at capture capacity
with zero tolerance. GPU quality and speed require separate measurements.

Measured checkpoint bundles record `capture_attention` in `sources.json`.
`restore-decoder-v1` reuses this option before verifying the original
ONNX and Torch exports and the selected package. Missing values in legacy
receipts default to eager. An older SDPA run without this field may fail
identity checks and require a new build. External graph inputs retain
their supplied semantics.

An application can also supply its own evaluation module directly.

```python
from pathlib import Path
from axonmill.compilers.export_decoder import export_forward

export_forward(model.eval(), Path("exports"), capacity=640)
```

The module takes one batch of token IDs with `use_cache=False`, returns
`.logits` in BF16 and exposes `config.vocab_size` and
`config.max_position_embeddings`. Use a trusted CPU module with BF16
parameters. Pass the resulting decoder.onnx and decoder.pt2 to
`decoder-v1 --graph exports/decoder.onnx --peer-graph exports/decoder.pt2`
with the usual host and output arguments.

The current lowering supports a single token sequence with embedding,
bias-free projections, RMS normalization, split-half rotation, full causal
attention, SiLU, residual additions and products. It checks the actual
causal mask and scaling and preserves grouped head normalization. A
different ATen decomposition or unsupported operation can fail capture.
Position tables are computed from token-independent expressions. KV
allocation and incremental execution stay outside the captured graph.
A deterministic full-context forward must match both the normalized module
and its exported program exactly before serialization. This check covers
that input only. The generic module entry point does not certify parameter
provenance against a separate checkpoint.

### Automatic decoder tuning

Run this on the target GPU with a matching MuxRT decoder builder and runtime.

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --checkpoint "$CHECKPOINT" \
  --capacity 640 --auto-tune --max-session-mib 128 \
  --audit-weights --bundle-runtime --output tuned
tuned/bin/muxrt generate tuned "The capital of France is" 12
```

For existing graphs use `--graph decoder.onnx --peer-graph decoder.pt2`
instead of the checkpoint, capacity, weight audit and runtime bundle options.
The 128 MiB example covers one session workspace. Leave room for weights and
runtime overhead. Increase the budget if even the smallest plan cannot fit.

AxonMill packs scratch space, sizes prefill blocks and sets a 16-turn direct
stream by default. Explicit prefill and stream limits still apply. Built-in
or external strategies compete on both imports. Selection checks generated
IDs and ranked scores against the seed and may retain the seed. A failed
competition with no qualifying alternatives stops publication.

For automatic block sizing with the built-in fusion strategy and automatic
panels, the largest block that fits the workspace budget remains the seed.
AxonMill also times a smaller block on the combined graph, with paged and
contiguous KV storage. It selects a supported multiple of 16 at most half
the smaller of the seed width and the longest prompt common to both panels.
The intermediate blocks omit the output projection and any suffix proven
independent of future state. History writers and custom calls are retained.
The builder inspects workspace and prepares scratch storage separately for
each candidate. The same score, latency and memory checks apply to all plans.
An explicit numeric block size, custom strategies, windowed history or a
request for all logits excludes this extra search. Existing fixed plans
keep their original behavior.

With automatic sizing and automatic panels the built-in fusion strategy
also tries [terminal projections](#optional-terminal-projections) when
the final-row proof can reach farther back through the graph. It rebuilds
parallel projections and residual normalization around the new boundary.
The ordinary combined plan stays eligible. Both paged and contiguous
variants run on the original inputs with the same top-eight score checks.
No extra plan is added for a graph with no eligible extension. An explicit
`--terminal-projections` already includes the wider suffix in the seed.

For contiguous history, MuxRT reports full histories and token feedback as
`direct-rows-v1-16-<name>`. The reservation equals capacity times row bytes
before arena alignment. Windowed histories still use paged storage. The
verifier also accepts older workers that report all full histories as padded
pages. Keep each package with its worker and repeat qualification when
rebuilding with a different physical layout.

The default timing panels use distinct token sequences with three lengths
up to 512, reserving 16 tokens for generation. They require at least 19
positions and two vocabulary entries. The primary deployment records the
generated inputs in `competition/trials.json` under `calibration_panels`.
With `--auto-tune`, both generated and user-supplied panels time the first
token and the next 15 separately. Use a matching MuxRT builder supporting
`--measure --decoder --generated 16`. Explicit plan measurements without
`--auto-tune` retain 17 total tokens. Replay checks the timing field and
score count against the budget and rejects mixed-length repeats.
Pass `--measure-plans screen.json holdout.json` to use representative input
instead. Add `--check-prompts` for independent prediction checks. Timing
panels cannot establish task accuracy or parity with external engines.

### Fixed single-session preview

Pass `--fast-decode` to `decoder-v1` to use the same combined CUDA graph
proposal as the measured search, with no timing trials. Defaults are 512
prefill rows and 16 direct turns. The optimizer packs scratch lifetimes
and limits diagnostic rows. It keeps the seed if the worker or graph
does not offer replay. An invalid identity or a failed import still aborts
the build. Inspect `plan-choice.json` in the deployment to distinguish
`combined_graph` from `original`. This receipt describes a fixed choice.
Use `--auto-tune` instead to compare candidates on the target device.
Omit both options to use the ordinary seed and manual plan flags.

### Compare stepwise CUDA Graph updates

With a direct stream of two or more turns, the default paired decoder
search can offer `combined_graph` alongside `combined_contiguous`. The
base mapping must advertise `decode_graph` with matching graph and weight
digests. The plan requests contiguous history. Workers offering
`unpaired_decode_graph` alongside `decode_graph` also allow replay when
the graph has no eligible projection pairs. On capable workers the default search tests `seed_graph` against
the direct contiguous seed even when cross-node rewrites are enabled.
`--no-fusion` still excludes cross-node rewrites. Older workers keep the
paired-only path.

With `--auto-tune --reserve-session`, AxonMill measures these controls
when both structures support replay and the input uses paged history.

| Structure | Direct | Direct contiguous | Replay contiguous | Replay preallocated |
|---|---|---|---|---|
| Seed | original | contiguous | seed_graph | seed_graph_reserved |
| Cross-node | combined | combined_contiguous | combined_graph | combined_graph_reserved |

Compare adjacent columns within the same import, prompt and timing order
to isolate layout, replay and arena allocation. Compare rows in the same
column to evaluate cross-node rewrites. Selection compares every complete
candidate with the original. Pairwise timing changes are diagnostic only.
Without tuning the fixed reservation still requires a replayable combined plan. A transformation can
change workspace demand independently of replay. Each proposed combination
undergoes its own device inspection and both timing orders. Identical plans
are deduplicated before measurement.

With automatic prefill sizing and generated timing panels, the search
can also offer `terminal_graph`, `terminal_query_graph` and `blocked_graph`.
Each has the same prompt layout as its direct counterpart. The optimizer
rechecks replay eligibility after each rewrite, then computes temporary
storage and inspects the resulting plan independently. This keeps the
decoder backend comparable when evaluating different prompt strategies.
The fixed preview still uses the combined plan. Supplying a fixed
`--prefill-rows` skips the automatic prompt alternatives.

The worker owns all live graph handles. No CUDA address is exported.
With a worker advertising both `graph_prefill` and `decode_graph`,
`--linear-provider cublas-prefill-shared --linear-min-rows 128` can also
test shared prefill storage with native graph decode. Use
`--linear-provider cublas-prefill-packed` for separate weight copies.
Neither mode delegates decode. Both can increase peak memory and fail the
ordinary internal peak check. Other providers, event trials and collector
runs keep their existing search. A fixed plan may omit graph replay.
Use `--auto-tune --decode-first` to measure this candidate on both imports.
Peak memory, reservation, first-token time and output checks still apply.

### Protect a measured decoder plan

To keep a previously selected graph eligible during a new competition,
supply its physical graph digest on both build and replay. For example,

```sh
graph=$(jq -er .artifact.graph_sha256 "$PREVIOUS/onnx/competition/policy.json")
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --checkpoint "$CHECKPOINT" \
  --auto-tune --capacity 640 --max-session-mib 128 --protect-graph "$graph" --output "$PAIR"
reports="$PAIR/onnx/competition"
"$OPTIMIZER" select-graph-v1 "$reports/run-0.json" --repeat "$reports/run-1.json" \
  --max-session-mib 128 --min-speedup 1 --require-top-scores --protect-graph "$graph" \
  --verify-policy "$reports/policy.json"
```

For a fast or tuned preview built with a current MuxRT builder, read
`.physical_plan_sha256` from `sources.json`. The builder computes it with
the same manifest rules as the measurement runner. A fixed plan still
needs fresh measurements before it can become a protected baseline.
Older tuned bundles can use `.tuning.graph_sha256`. When both fields
exist, they must agree. When protection
was enabled, `.tuning.protected_graph_sha256` records the reference for
that build. The `.checked.graph_sha256` field identifies the logical
source and cannot distinguish deployment plans. Use the same weights
and stream settings for comparisons.

The digest identifies a physical plan within the new measurements.
Previous timing samples are never reused. The plan must occur exactly
once in the candidate set and pass the current seed checks on both
panels. Protection requires ranked scores and repeated reports.
A replacement must also keep both phase medians at or below the
protected plan for every case, launch order and import. It cannot grow
the session reservation or observed peak. Ranking uses the screening
panel. A failed holdout returns the protected plan. A missing or invalid
protected plan stops publication. Unprotected competitions retain
their original seed fallback.

### Bundle the runtime

Use a trusted extracted Linux decoder-runtime and matching decoder-builder.
Leave the installed bin directory and license files in place during the build.

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --checkpoint "$CHECKPOINT" \
  --capacity 128 --stream-turns 16 --bundle-runtime --audit-weights --output decoder
decoder/bin/muxrt generate --stream decoder "The capital of France is" 12
```

For a measured bundle use `--capacity 640 --auto-tune --max-session-mib 128`
in place of the capacity and stream options above. Adjust the per-session
budget to fit your hardware. The `tuning` field in sources.json records the
hardware, budget, ranking, screened plan, selected plan and the selected
plan's holdout scores. Add `--decode-first` to prioritize continuation among
eligible plans. These scores compare with the original plan on the same
device. External engine qualification still requires the separate suite.
Temporary trials are removed after
packaging. To retain the complete competition reports for replay, build a
pair without `--bundle-runtime`.

This mode implies `--text --single-deployment` and excludes `--keep-exports`.
It checks both sources and builds the ONNX deployment. The optimizer
copies the host, NVIDIA probe, license and notices, records their hashes
in runtime.json and checks the staged host before publishing the directory.
When the native host advertises `generate --stream`, AxonMill compares its
output byte for byte with whole generation on "Hello" for four tokens
(one for capacities below 16). Older hosts run a single-token smoke test.
Omit `--stream` when using those hosts. Use the original two-deployment workflow for qualification.

Move the entire directory together. Deployment needs a compatible NVIDIA
device, driver and system libraries. Check model licensing before sharing
weights. The included notices cover the runtime.

### Choose a batch width at fixed concurrency

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --checkpoint "$CHECKPOINT" \
  --capacity 128 --prefill-rows 16 --max-sessions 4 --max-session-mib 1024 \
  --measure-widths 2 4 --output "$PAIR"
```

Width calibration requires a MuxRT builder with `--stage-widths`.
AxonMill prepares the primary graph once, plans the serial baseline and
stages the other widths together from that base. Each width gets a
separate native inspection and budget check. Verified trial weights can
share storage. The independent peer import still checks the winner before
publication. Fixed-width builds do not need the new option.

For a single deployment or runtime bundle, width calibration also builds
and verifies the peer at the chosen width before discarding its temporary
copy. The published deploy.json pins the measured scheduler. The source
receipt covers the final deployment, width-policy.json and width-report.json.
Use a matching MuxRT decoder builder for the installed wrapper
`muxrt-build-decoder OPTIMIZER CHECKPOINT OUTPUT --measure-widths 4 4096 2 4`.
Here 4 is the number of sessions, 4096 is their combined MiB limit, and
2 and 4 are the widths to compare with width 1.

The same option works with `--graph` and `--peer-graph`. MuxRT measures
widths 1, 2 and 4 on the target GPU with four session slots throughout.
The budget covers the combined session reservations. Keep the same
scheduler at deployment. Use a greedy incremental plan and enough context
for the two built-in short bursts (at least 27 tokens). Omit direct stream
options, manual batch sizes and single-session plan measurement.

For longer contexts, use a matching MuxRT builder and add
`--width-workloads widths.json` alongside `--measure-widths 2 4`.
The following example uses a graph of capacity 640.

```json
{
  "schema": "decoder-width-workloads-v1",
  "bursts": [
    {"prompt_lengths": [16, 128, 512, 32], "generated": 16},
    {"prompt_lengths": [512, 256, 64, 128], "generated": 8}
  ]
}
```

Supply two or more distinct bursts. Each prompt occupies its specified
number of rows and each additional token after the first uses one more.
The measurement uses synthetic token IDs, so the file can describe request
sizes without raw prompt text. MuxRT checks capacity before timing.
AxonMill verifies the ordered workload digest against both the input and
the measured trials and retains it in the selected policy. Replay with
`select-decoder-width-v1` recomputes the digest from the trials.

AxonMill ranks widths by their weakest median speedup across the bursts.
MuxRT checks the local device, scheduler and package identities before
publication. Only the primary import is timed. The second import must
produce identical execution files and weights under the selected plan.
With `--single-deployment` only source equivalence is checked for the peer.
Find `width-report.json` and `width-policy.json` inside the primary deployment.
These measurements compare the engine with its own width-one baseline.

### Size prefill for a session budget

Add `--prefill-rows auto --max-session-mib 128` to a greedy incremental
`decoder-v1` build to let MuxRT inspect candidate workspaces without running
inference. AxonMill chooses the largest inspected block that fits, up to
512 rows and the graph limit. Explicit coalescing sets a lower bound.
Each candidate accounts for requested memory packing and ring history.
The budget covers workspace rounded up to MiB per session times the
session count. Allow extra device memory for weights and runtime overhead.
If no candidate fits, the build fails. Numeric widths still default to 128.

Read `prefill-budget.json` in the primary deployment for the initial choice
and workspace estimates. With `--measure-plans`, see `prefill_budget` in
`competition/trials.json`. Timing and strategy selection start from that
choice. Larger blocks can reduce prompt splits at the cost of memory.
Benchmark the resulting deployment on the intended workload before release.

### Select a decoder plan on the target GPU

Add `--measure-plans SCREEN HOLDOUT` to the portable `decoder-v1` command
with `--checkpoint` or a Torch and ONNX graph pair. Use a matching MuxRT
builder with `--stage-plans` and a fixed direct stream profile. Each
frontend stages its ordered alternatives in one import call. MuxRT shares
a private weight copy across trials when hard links are available.
When a fresh base advertises `stage_exports`, the next export goes
straight to the staging command. Older builders receive a base directory.
AxonMill releases its temporary base weights as soon as all trials for
that import pass verification. Caller-provided directories are preserved.
Identical weights can be pooled across imports for a single deployment.
A link outside a trial group fails verification.
Keep the trial files immutable. Only the selected deployment survives
cleanup. Older builders still support individual imports without
`--measure-plans`.

```bash
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --checkpoint "$CHECKPOINT" \
  --capacity 640 --prefill-rows 512 --stream-turns 16 --max-session-mib 512 \
  --measure-plans screen.json holdout.json --output "$PAIR"
```

Each panel is a JSON array of at least three distinct objects containing
only `token_ids`. Supply disjoint prompts and matching length sequences
with at least two lengths. Leave room for 16 additional positions.
Use representative traffic. The screen chooses a plan and the holdout
can veto it. The control comes from the supplied plan flags. Defaults
try the seed, paired and combined rewrites with both paged and contiguous
history. Each plan competes independently. The device reservation and
output checks apply to every combination before selection. External proposals,
pipelines or feedback searches replace the built-in alternatives. The
control always participates. Duplicate and over-budget alternatives are
removed before timing. With no eligible alternative the command fails
without publishing. Omit the measurement option for a fixed build.

Use `--check-texts texts.json` with a measured checkpoint build to replay
unlabeled prompts outside the timing and memory measurements. Each item
can be a string for a single prediction or an object with a positive
integer `check_steps` for a longer greedy continuation. The count includes
the first token. For example, a mixed panel could contain

```json
[
  {"text":"A compass points","check_steps":8},
  {"text":"用一句话介绍月球。","check_steps":4},
  "Three plus two equals"
]
```

AxonMill uses the checkpoint tokenizer on the build machine with special
tokens enabled, padding and truncation disabled. To use already encoded
prompts with `decoder-v1`, pass `--check-prompts checks.json` instead.
Replace each text with its `token_ids` array and retain the requested
`check_steps`. For example, `[{"token_ids":[9,11,4],"check_steps":8}]`
requires eight predictions. Prompt and output must fit the exported context.
Identical token inputs remain duplicates even with different lengths.
Keep the panel disjoint from timing cases and external release questions.

For multiple predictions the collector requests a single first ID, resumes
the same session for the remaining IDs and checks the boundary. There is no
early stop. A plan must preserve every ID of the original on both imports,
in addition to matching the ranked traces on the timed inputs. A mismatch
excludes the candidate before ranking. An unstable original invalidates
the comparison. This checks preservation of the original behavior.
Task accuracy still requires a separate labeled panel and external peers.

Single-prediction panels retain `decoder-replay-v3` and their previous
digests. When any row requests a continuation, `decoder-replay-v4` records
the ordered prompt hashes, lengths and all predicted IDs. The optimizer
binds this ordered panel to `tuning.check_cases_sha256` in the runtime
receipt. Keep the encoded input file and supply `--check-prompts` to
`select-graph-v1` to verify the exact panel and lengths on replay.
Only the offline tools process the check panel.

This path measures both imports on one GPU with one session. Both use
the same worker, stream policy and weights. It requires a positive
session budget and cannot combine with automatic history selection.
Each plan runs in both orders,
seven samples per case after warmup. Check first token and next 16
tokens separately at every length. A change in output IDs, higher
measured peak, larger session reservation or a slower phase rejects the
alternative. The selected package must also pass uninterrupted generation.
These comparisons against the initial plan do not replace external
accuracy and performance qualification.

#### Fit measured plans to a session budget

Add `--compact-diagnostics` to pack temporary buffers and limit the
number of full-vocabulary rows produced at once in diagnostic mode.
For example, use the command above with `--max-session-mib 83` and
`--compact-diagnostics` for the tested Qwen3-0.6B checkpoint.
Production prefill still processes up to 512 rows. Both export paths
must accept the same final plan. To preserve the full diagnostic block,
use `--pack-scratch` alone. Neither option changes model precision.

The optimizer computes live ranges separately after each graph rewrite,
including feedback proposals. It inspects the packed plans again before
budget filtering, so the control and alternatives all use their final
reservations. Prefill and decode can use different validated linear
providers when they have the same data and state dependencies. Supply
unpacked proposals when requesting automatic scratch placement. The
reported reservation covers one session. Weights, runtime and driver
allocations contribute separately to the process peak.

Find the raw reports and decision under `competition/` in the primary
deployment. To replay the decision with the built-in selector run

```bash
D="$PAIR/onnx/competition"
"$OPTIMIZER" select-graph-v1 "$D/run-0.json" --repeat "$D/run-1.json" \
  --max-session-mib 512 --min-speedup 1 --verify-policy "$D/policy.json"
```

Paired measurement keeps the selected deployment from each capture. The
two groups keep separate private weight files through measurement and
publication, with a fresh digest check before publication. The delivered pair
shares neither weight files nor writable state. Rebuilding the second
export after timing is unnecessary. Fixed plans still import each source
once with the same plan.

With `--single-deployment`, both imports are still staged for measurement.
Only the primary deployment is delivered. Its competition records can
stay on the build machine.

### Audit checkpoint weights before publishing

Add `--audit-weights` to `decoder-v1 --checkpoint` for a BF16 safetensors
checkpoint with shared rotary tables and tied or independent output weights.
The build verifies every serialized parameter against the staged bytes.
It writes `weight-audit.json` at the output root only after the checks pass.
With two deployments the tool checks both and requires matching reports.
In single-deployment mode it audits the delivered package only. A failure
discards the entire staged output. Generated cosine and sine tables are
recorded separately and covered by the payload digest. The audit does
not establish their numerical correctness.

To check an existing pair without rebuilding, run this in the build
environment with PyTorch, NumPy and safetensors installed.

```sh
"$OPTIMIZER" audit-decoder-v1 "$CHECKPOINT" "$PAIR/onnx" --peer "$PAIR/pt2" > "$WORK/audit.json"
```

Omit `--peer` for one deployment. The same successful paired report can
be supplied in both audit positions of the MuxRT quality command. Keep
both deployment directories and original exports for release qualification.
The native runtime has no audit dependency.

### Single deployment from two sources

Use `--single-deployment` to keep one runnable directory while checking
both exports. Fixed plans use a MuxRT builder with `--inspect-source`.
Measured plans verify the selected second deployment before discarding
it, so they need no further source inspection.

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --checkpoint "$CHECKPOINT" \
  --capacity 128 --single-deployment --text --output "$OUT"
"$HOST" generate "$OUT" "The capital of France is" 12
```

Checkpoint builds plan from ONNX. With existing exports pass
`--graph PRIMARY --peer-graph PEER` to choose either format first.
The independent importer streams the peer's live constants and checks
the logical graph and weights against the primary plan. A mismatch
discards staging. No second worker or weights file is published.
The decoder-sources-v1 receipt in sources.json distinguishes this check
from decoder-pair-v1. It records the original files, normalized peer
identity, tools and primary package. Temporary exports and the primary
base can still consume space during the build. For dual-frontend execution
and independent qualification, omit `--single-deployment`.

### Optional native text completion

Add `--text` when building from a checkpoint with tokenizer.json and EOS
IDs. Each deployment gets tokenizer.json and a decoder-text-v1 text.json
binding the tokenizer and manifest digests. The EOS list comes from
generation_config.json when supplied, otherwise config.json. Other
generation settings and chat templates are not applied. The optimizer
checks the measured tokenizer digest again when promoting a text package.

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --checkpoint "$CHECKPOINT" \
  --capacity 128 --text --stream-turns 16 --output "$PAIR"
"$HOST" generate "$PAIR/onnx" "The capital of France is" 12
```

Use MuxRT decoder-runtime or the full build for `generate`. The graph-only
runtime still accepts token IDs. The generated continuation is displayed
up to the first EOS token. MuxRT aa3a9847 stops execution at EOS.
To compare the deployed policy with alternatives on the target GPU,
use [stream selection](strategies.md#tune-a-direct-stream-without-rewriting-the-graph).
The selected directory also supports `generate`.

## Start from a standard Torch decoder export

Use a trusted static BF16 export. The writer accepts causal
`torch.nn.functional.scaled_dot_product_attention` with default scaling,
zero dropout and no explicit mask. It follows the three projection edges,
so their head views may be interleaved. Each input matrix uses
`x.view(rows, heads, width).transpose(0, 1)`, with an explicit head count
or -1. The result uses `out.transpose(0, 1).reshape_as(q)` where q is the
original query matrix. Unequal query and KV head counts require
`enable_gqa=True` and an integral group ratio. Head views and the
unflattened output must stay private to the region.

From the AxonMill checkout, write the standard opset 23 graph into an
existing directory. The output filename must be new.

```sh
python3 -Bm axonmill.compilers.standard_onnx decoder.pt2 decoder.onnx --external-data
```

The writer validates the ONNX model before moving it into place. Keep the
adjacent digest-named data file with it. For diagnostics the Torch replay
preserves the original SDPA call and grouping flag. Inference on a different
backend can still round BF16 differently. Verify generated IDs and logits.
Both source formats can independently use the planner below.

## Build a matched decoder pair

Build the portable optimizer once and point it at an installed MuxRT host
with the matching graph builder. Use two trusted exports from the same
checkpoint and an output path that does not exist.

```sh
python3 -Bm axonmill.compilers.build_optimizer "$OPTIMIZER"
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --graph "$EXPORTS/decoder.onnx" \
  --peer-graph "$EXPORTS/decoder.pt2" --output "$PAIR" --prefill-rows 512
```

For a fixed greedy decoder, pass `--stream-turns 16` to
bind a direct SDK turn limit before hashing both deployments. The valid
range is 1 through 16. Optional `--cpu-placement` accepts `inherit`,
`compact` or `pair`. Specifying only placement sets the limit to one.
These defaults apply to one direct SDK stream. They can coexist with
`--max-sessions 3 --batch-size 2` in a fixed build. Shared service admission
and batch limits still come from the manifest. Measured stream selection
continues to require a single-session deployment.
Omit both flags to preserve the importer's deployment. Rebuild the pair
to change this policy because editing either deployment invalidates its receipt.

Either format may come first. Candidate generation, external strategies
and selection run once on `--graph`. The importer independently normalizes
the peer and applies that exact plan. Both packages must match in graph,
weights, plan, worker, manifest and deployment settings. The two export
digests and source mappings must be distinct. A mismatch aborts the whole
build. The temporary base is released before the second import, so allow
space for two complete packages in addition to the source files.

The new directory contains `onnx/`, `pt2/` and `pair.json`. Each child
can run independently. Search decisions, if requested, live with the
first child. The receipt binds the source files, mappings, shared files,
optimizer and importer. The weight digest covers the normalized payload,
including imported ONNX external tensors. Retain the original exports
and the exact tool when archiving the receipt.

The standalone decoder also accepts the source CLI's prefill, fusion,
window and scratch planning flags. For example, use `--fit-history
--pack-scratch --max-sessions 3 --batch-size 2` to inspect memory plans
with three admitted sessions and up to two active rows. Without
`--peer-graph` the original single-deployment layout remains unchanged.

From the MuxRT checkout, replay an existing pair without rebuilding it.

```sh
python3 -m replays.benchmarks.graph_release "$HOST" "$OPTIMIZER" \
  "$EXPORTS/decoder.onnx" "$EXPORTS/decoder.pt2" --pair "$PAIR" \
  --prompt 1 8 15 --count 4 > replay.json
"$OPTIMIZER" verify-decoder-v1 replay.json --require-pair --require-prefix-replay
```

Replay checks both installed artifacts and stream behavior. It does not
repeat the search or establish external quality and speed parity. Keep
the independent planning workflow to compare strategy decisions across
frontends. The file hashes check consistency of trusted inputs and do
not authenticate an untrusted package.

## Build with an installed MuxRT

Unpack the matching MuxRT host and graph builder archives together. Activate a
Python environment containing the source framework. Pass the trusted binary
path explicitly. The child importer uses python3 from PATH in isolated mode.

```sh
python3 -I axonmill/compilers/prefix.py decoder.onnx deployment \
  --muxrt "$INSTALL/bin/muxrt" --greedy --prefill-rows 512 --pair-projections
```

Use a new destination for each run. A supported Torch export (.pt2) works
through the same command. The source is normalized once. MuxRT then checks
the proposed plan against the exact base graph and weight bytes. Allow
temporary space for two packages. The temporary base is removed on exit.
The final deployment includes prefix-plan.json for audit. The runtime
ignores this file. Measure accuracy, prefill and decode independently.

#### Resuming a chunked prompt

For a direct incremental decoder that receives prompt chunks, try
`--prefill-rows 512 --coalesce-rows 128` with a compatible MuxRT
builder. This chooses a full contiguous reservation for the session
history. A remaining prompt of at most 128 rows can run as one block
even if the previous input stopped inside a logical page. The request
block limit still applies. Longer runs retain the page alignment rule.
The compiler requires an integer from 2 through the plan's prefill
limit and rejects windowed history or a full-recomputation plan.

This option is off by default. Select a bound on the target device with
split prompts. Compare against the same contiguous layout without
`coalesce_rows` and measure from submission of the final chunk to the
first generated token. A large unaligned block can be slower than two
aligned launches. Single-message timing panels cannot select this bound.
Check session memory independently when switching from lazy allocation.

#### Skipping unused prompt predictions

Use `--skip-prompt-logits` to test an incremental greedy plan with a
terminal linear projection and a prompt block larger than one row. The
compiler requires `last_logits`. The engine decides per request which blocks
still have prompt input, including pauses awaiting more input. Those blocks
retain state and an initialized feedback page but produce no scores. This also
omits nonfinite checks for those unused scores. Full-logit diagnostics still
compute every position.

When additional output work follows the last state writer, the planner
sets `prompt_tail` to the first logical node that can be dropped on an
intermediate block. The input and all external calls stay before this cut.
MuxRT verifies it before lowering and excludes only the affected requests
from each batched launch. The final block reads the full accumulated KV
history. Binding traces distinguish `skipped_prompt_tail` for physical
instructions from `skipped_prompt_logits` for the vocabulary projection.
The activity auditors reconcile these markers with projection and attention
launches. Older packages without the cut omit only the final projection
and sampling when they set `skip_prompt_logits`.

Keep this option off by default. On RTX 5060 Ti with SmolLM2-135M BF16 and
four 128-row blocks, the 512-token prompt required one vocabulary projection
instead of four. Three disjoint prompt ranges reduced median time to first
token by 2.2–3.8%. The paired decoder selector retained control because both
phases did not improve consistently. Repeat this test for the target device
and workload before selecting a plan.

Before publishing a deployment, AxonMill reads the staged manifest,
checks the normalized graph and hashes the staged weights. It compares
the imported prefix policy, state owners, page group assignments and
dtypes against its proposal. An older importer that drops a requested
field fails this check. Each owner must have a distinct group.

Use `--max-session-mib N` with `--muxrt` to reject a deployment when the
engine's per-session device reservation times the requested batch width
exceeds N MiB. This excludes resident weights, shared work and other
processes. Live admission remains with MuxRT. A failed import leaves no
published deployment. For the Qwen3 0.6B example with a 512-row block,
paired projections and a 5242880-byte diagnostic logits budget, a single
slot required 69 MiB. A 68 MiB limit rejected the same deployment.

Use `--fit-history` to select history storage offline. Pass a source graph
or a previously imported base. Both formats use the same analysis.

```sh
python3 -I axonmill/compilers/prefix.py source.onnx deployment \
  --muxrt /path/to/bin/muxrt --fit-history --max-session-mib 1
```

AxonMill proves mask support once and asks the installed MuxRT worker to
inspect full history and, where proven, bounded history with compact scores
and eligible circular pages. Shared producers retain the widest required
span. The policy compares workspace bytes after any requested scratch
packing. A tie keeps full history. An unproven prefix retains replay.
The per-slot MiB ceiling is applied before multiplying by batch width.
AxonMill rechecks the selected reservation after import and records sizes,
identities and the fallback reason in `history-choice.json`. Explicit
`--ring-history`, `--window-history` and `--compact-scores` select manual
policies and cannot be combined with automatic selection. This procedure
optimizes reserved workspace. Timing and process peak measurements remain
separate.

To build several candidates from one export, keep the unplanned base.
The last two commands need only standard-library Python and the installed
MuxRT graph builder. They never invoke the base package's worker or read
the original framework export.

```sh
"$INSTALL/bin/axonmill-graph" --muxrt "$INSTALL/bin/muxrt" decoder.pt2 base
python3 -I axonmill/compilers/prefix.py base fast --muxrt "$INSTALL/bin/muxrt" --greedy
python3 -I axonmill/compilers/prefix.py base control --muxrt "$INSTALL/bin/muxrt" --greedy --replay
```

## Reproduce

From AxonMill, set BASE to a trusted MuxRT graph export directory created without a plan. Both Torch export and ONNX use the same normalized graph. The planner requires Python 3.10 or newer and its standard library.

```sh
python3 -m unittest discover -s tests -p test_prefix_plan.py
python3 -m axonmill.compilers.prefix "$BASE" plan.json
python3 -m axonmill.compilers.prefix "$BASE" replay.json --replay
```

The input files are package/muxrt_model.json and package/weights.bin. No worker code is executed. From MuxRT, apply the plan with `python -m builders.graph BASE DEST --worker WORKER --plan PLAN`. MuxRT checks the original graph and weight hashes and validates state requirements at load. Use the same source, weights, worker and inputs for the forced replay control.

## Scope and milestones

1. For static BF16 matrices, propagate row, key, score, bias and probability axes. Preserve only required key, value and output histories. Future positions must be masked with exact negative infinity. Earlier positions and the diagonal may be finite or negative infinity, with at least one finite entry per row. Unmasked attention and finite penalties for future keys require replay. Unknown signatures fail explicitly. Projection and dot products are assumed finite.
2. Extend analysis to mixed state and real token generation. Compare every step to full recomputation, including state position and logits. Track rejected graphs and replay reasons separately from execution speed.
3. Compare alternative legal plans offline on a frozen engine. Hold checkpoint, precision, pruning and speculative decoding fixed. Report both phase throughput, accuracy and peak memory. Qualify BF16 before FP4. Live paging, scheduling and device memory policy stay in MuxRT.

The v1 plan carries version, axes in node order, history IDs, a nullable fallback reason, graph_sha256 and weights_sha256. The graph digest uses Python json.dumps with sort_keys=True and default separators, encoded as UTF-8. The weight digest covers raw bytes. These identify the source, without authenticating the producer. Page layout stays local to the consumer.

## Static sliding windows

For an explicit square BF16 additive bias, future columns cannot affect
the softmax if their scores stay at negative infinity. A static window
may also hide old keys. The proof checks each row for a nonempty set of
visible keys and assumes finite scores after adding visible biases.
NaNs, positive infinity and fully blocked rows fail this proof. A failed
proof selects replay and supplies no reusable history. Replay does not
make an undefined softmax numerically valid.

Analysis reuses a mask result only by immutable weight ID within one
compilation. MuxRT must independently check the bound bytes. Rebuild the
graph worker before deploying window plans. Older workers require
`--replay` for these masks. This rule enables append and retains the
existing history layout. A local mask alone cannot justify dropping a
page needed by another consumer or a restored session.

### Reading masks in physical order

The compiler records mask consumers in graph order, then reads the
requested masks in ascending byte offset. It hashes all bytes in that
same pass, including unrelated weights and unread tails of invalid masks.
An earlier projection may precede its first graph consumer in the file.
Rebuild plans after reimporting source graphs whose weight order changes.
The diagnostic still identifies the first failing node in graph order.

For a sliding mask the previous maximum span predicts a blocked prefix.
The compiler skips scalar decoding there only after comparing the entire
prefix with BF16 negative infinity. A mismatch triggers a full row scan.
The worker separately validates the mask from the deployed bytes.

On a local synthetic BF16 graph with 2049 positions, width 1024, 64
vocabulary entries and a 17-row sliding window, eight alternating warm
calls to `compile_plan(base, greedy=True, prefill_rows=17, ring_history=True)`
took median 54.27 ms at 0293794 and 5.63 ms with the sequential reader.
The returned plans were identical. This measures offline planning only.
To reproduce, use the graph_ring decoder with 2049 positions, export
the unplanned base once, warm both compiler versions and time calls
in one Python process with the same base on a memory-backed filesystem.

### Optional score windows

Pass `--compact-scores` to propose `score_windows` for the temporary
matrices in explicit masked attention. Each score node gets the largest
span across all its bias readers. A full-width reader rules out shrinking
that matrix. Another use of the same K/V state can require full history
without forcing this matrix to stay wide. Replay carries no window claims.

This option works independently or alongside `--window-history` or
`--ring-history`. Use the matching MuxRT inspector and worker. The worker
verifies the actual mask values, preserves the Softmax reduction order
and reports the new scratch bounds. Recompute slot assignments from
the new inspection. In MuxRT run `replays.benchmarks.graph_score_window`
to compare shared score readers and `replays.benchmarks.graph_ring` for
ragged requests. Compare whole workspace and measured workload latency
before selecting a candidate. Other tensors can dominate shared slots.

### Optional page retention

Pass `--window-history` to the prefix compiler to propose
`history_windows` in a v1 append plan. For a visible key j of query i,
the required span is i − j + 1. Take the maximum across the entire mask
and then across all key and value uses of the physical producer. A key
view refers to its original row producer. An unrestricted GQA use forces
full retention. The compiler omits unbounded states and emits no windows
for replay. The option is off by default.

A compatible MuxRT worker rechecks the actual masks and all readers.
Run `replays.benchmarks.graph_window` in MuxRT to compare full replay,
append and bounded append on the same graph. Check both page counts
and arena bytes. A multi-page lease can stay allocated even after some
pages become unreadable. The initial session reservation is unchanged.
Measurements on the synthetic 17-token window showed lower live bytes
but variable latency, so this is not a deployment recommendation.

### Optional fixed payload reservation

Use `--ring-history` to include the window analysis and propose a smaller
session reservation. For page width 16, maximum block B (1 for single-row
execution), and span W, let R = ceil(B / 16). Reserve
ceil((B + W − 1) / 16) + R + (R − 1) slots. This covers the previous
transaction, a contiguous write and unused tail slots at wraparound.
Emit `history_pages` only for producers where this beats full capacity.
The logical directory still covers every position. MuxRT recomputes the
bound before allocation. Before publication AxonMill independently checks
the claimed ring size against the window and maximum block, then verifies
the imported group and replay recovery for every history, including
full-length KV and the sampled token IDs. Each group declares one layer,
zero per-token bytes and a per-sequence payload of 16 rows per physical
slot plus eight directory bytes per logical page. BF16 rows use two bytes
per feature. A sampled ID uses four bytes. These fields exclude allocator
padding. Rebuild legacy fixtures missing the per-sequence or recovery
fields before using the deployment verifier.

Run MuxRT's `replays.benchmarks.graph_ring` with a matching rebuilt worker.
The synthetic 513-row BF16 graph used 6 payload slots instead of 33 and
reduced the per-session grant from 2 to 1 MiB. Preallocation can increase
live bytes on short prompts. Keep this opt-in until workload measurements
cover prompt lengths, concurrency and latency.

## Greedy token feedback

For a graph whose input is an integer vector embedded through an immutable table and whose output is one logit row per position, run:

```sh
python3 -m axonmill.compilers.prefix "$BASE" generate.json --greedy
python3 -m axonmill.compilers.prefix "$BASE" control.json --greedy --replay
```

This explicit choice asserts that the output represents vocabulary logits. Equal dimensions alone cannot establish their meaning. The compiler verifies capacity and vocabulary width, then emits `generation` with value `greedy`. The last row is consumed by sampling. Retaining a vocabulary-sized logit history is unnecessary. MuxRT binds an integer feedback state and determines its device layout. The replay control uses identical greedy selection and recomputes every prefix. The adapter currently accepts one sequence, positive generation length, and no stop token.

The joint test is `python -m builders.graph.check_generation HOST WORKER --optimizer PATH_TO_PREFIX_PY` from MuxRT. It compares the complete logits at every step, the selected IDs, and continuation from a replayed prompt against a trained BF16 test network.

## Transposed key views

For append-only plans, `key_views` can map a logical key transpose to its direct row producer. The planner moves the history requirement to that producer. For example, if the value is also the input to the transpose, the two consumers use the same pages. Different key and value projections still own separate histories. The consumer retains the original graph for validation and uses token-major rows in its attention kernel. Replay never uses this rewrite.

Use the two `builders.graph.check_prefix` commands in MuxRT to compare the fixed materialized layout with the generated layout on a frozen worker. Count state groups and executed graph nodes independently of end-to-end throughput.

## Separating prefill and decode

For stable greedy graphs the planner emits `prefill_rows` bounded by capacity and a configurable ceiling of 1 to 512. The default is 128. This bounds the workspace while allowing eight complete 16-row pages in one turn. Use 16 with older workers. Use `--prefill-rows 1` for a serial control. The number is an upper bound for contiguous prompt work. The consumer chooses the actual extent and must stop at the end of available input. New tokens depend on previous sampled IDs and advance individually. Forced replay and graphs without a causal proof omit this field.

The MuxRT command `python -m replays.benchmarks.graph_prefill HOST WORKER PATH_TO_PREFIX_PY` measures paired request limits on the same loaded package. The phase timing includes SDK and local pipe overhead. This comparison cannot establish throughput relative to a different engine.

For a stable greedy plan with a terminal linear projection and more than one row per turn, `last_logits` names the final output node. Prompt embeddings come from known IDs, so only the last row feeds generation. The runtime may skip earlier projections. Full replay and diagnostic traces retain the entire distribution. Pass `--all-logits` to disable this optimization. For historical comparisons, combine `--prefill-rows 16 --all-logits`. A non-aligned continuation fills the current page before starting a new contiguous run. Partial or rejected runs are managed by the engine.

Optional `--diagnostic-logits-bytes B` sets `diagnostic_rows` to the smaller
of prefill_rows and floor(B / (2 × vocabulary)). The plan requires
last_logits and enough bytes for a single BF16 row. Omitting the option
keeps the full prompt block available for traces. This budgets only the
terminal projection payload. The consumer accounts for allocation
alignment, other live values and persistent pages. Verify the installed
consumer retained diagnostic_rows in the packaged graph before relying on
a reservation reduction.

Production generation and binding traces keep the original prompt ceiling.
Full traces may use smaller blocks and different kernel shapes, so compare
numerics at the same diagnostic limit. For a 151936-token vocabulary and
512 prompt rows, 5242880 bytes allows 17 rows. This is an example budget,
not a model default.

## Real checkpoint export

The optional [forward capture](#capturing-a-local-forward) uses Transformers
without remote model code. The tested checkpoints are SmolLM2-135M-Instruct
and Qwen3-0.6B. No layer shells or custom model forward are installed.

```sh
python -m axonmill.compilers.export_decoder "$CHECKPOINT" "$EXPORTS" --capacity 32
```

This writes decoder.pt2 and decoder.onnx. The tested toolchain uses Python 3.12, Torch 2.14, Transformers 5.25.1, Safetensors 0.8 and ONNX 1.24. The [standard ONNX writer](../axonmill/compilers/standard_onnx.py) serializes the same captured Torch program as opset 23 with no custom domains. It writes RMSNormalization, RotaryEmbedding, Attention, and a float32 SiLU expression with one final BF16 conversion. Full-width split-half tables must repeat the same values in each half. When the head width is a power of four, the writer scales Q by an exact power of two and sets the Attention scale to one to avoid rounding both Q and K. Regenerate earlier custom-domain ONNX artifacts from their checkpoints. Export only into a dedicated build directory. Keep checkpoints and exported weight files outside Git.

### Migrate archived Torch exports

The current MuxRT importer reads stock PyTorch graphs. Re-export from the
original checkpoint when it is available. For trusted static archives with
saved examples, run the following command from the AxonMill repository.

```sh
python3 -m axonmill.compilers.upgrade_torch old.pt2 standard.pt2
```

The converter recognizes the historical muxrt RMS, grouped RMS, rotary and
causal GQA calls and denoise spatial attention. It resolves the five schemas
while loading and expands the calls using the existing exporter expressions.
It requires one immutable output. Dynamic constraints, missing examples and
archives without legacy calls are rejected. A new destination is created
only after reloading the standard graph and checking exact agreement on the
saved example. This verifies the rewritten expressions on that input only.
It cannot reconstruct an arbitrary third-party implementation of a private
operator. Check against a known-good reference before deploying.
Regenerate mappings and plans from the new source. The utility runs
offline, needs PyTorch and does not call a MuxRT worker.

### Standard Torch decoder and logical replay

AxonMill exports an unweighted ATen RMSNorm with explicit epsilon, then
multiplies its BF16 result by the learned scale. Supplying the scale directly
to RMSNorm can change BF16 rounding. Grouped normalization flattens contiguous
heads and restores the original matrix with reshape_as. The ONNX writer
and error probes collapse these private edges on a copy of the FX graph,
keeping the terminal name for each logical operation. The probes share the legacy reader below. New decoder exports load with Torch alone.
MuxRT validates both source formats independently and owns runtime execution.

[Rotation and causal attention](../axonmill/compilers/decoder_attention.py)
use standard ATen operations. Rotation splits each head into halves and
multiplies the ordered pair of negative second half and first half by sine.
Attention repeats contiguous KV heads, scales BF16 dot products by inverse
square root of head width, adds an upper triangular mask above the diagonal
and uses FP32 softmax before converting back to BF16. Both the ONNX writer
and diagnostic replay verify the full data flow and reject shared
intermediates. Neither changes the exported program. Native runtime state
and scheduling remain outside the captured graph.

To check the serialized program separately from the exporter, run in a
Torch environment without importing AxonMill or MuxRT.

```sh
python -I - "$EXPORTS/decoder.pt2" 528 <<'PYTHON'
import sys
import torch
program = torch.export.load(sys.argv[1])
assert "muxrt." not in str(program.graph)
with torch.no_grad():
    logits = program.module()(torch.arange(int(sys.argv[2])))
assert torch.isfinite(logits).all()
print(logits.shape, logits.dtype)
PYTHON
```

Use the capacity chosen at export. For IDs starting at zero the entire
range must fit the vocabulary. At capacity 528 the SmolLM2-135M-Instruct and Qwen3-0.6B exports retained
483 and 507 logical calls respectively after folding 1774 and 1880 raw
calls. Both matched the previous native IR and produced finite BF16 logits
in isolated Torch 2.14 CPU execution.
The same request (IDs 1024 through 1535, 16 greedy steps) produced identical
IDs between formats for each model. This checks interoperability only.

For Qwen3-0.6B use a capacity of 64 for the checkpoint replay. The attention
adapter obtains both query and key normalization scales from each original
layer. Torch applies the scale independently to each contiguous head. The standard ONNX path reshapes to pairs of dimensions
`[-1, head_dim]`, applies last-axis RMSNormalization and restores the original
token matrix. No new prefix or scheduling rule is required. Run
`python -m axonmill.compilers.check_weights "$CHECKPOINT" "$BASE"` on each
base deployment. A separately serialized output table in a tied checkpoint
must match the embedding shape, BF16 dtype and every byte. The audit counts
both serialized tensors even though the package stores only one copy.

The BF16 audit accepts either a single `model.safetensors` or an indexed
checkpoint with `model.safetensors.index.json`. Supply just one layout.
Shard references must be local filenames. The audit opens each declared
shard once and compares its complete set of parameter names to the index.
Tied input and output tables can reside in different shards.

For a single file, checkpoint_sha256 remains the file digest. For indexed
weights, build a dictionary mapping the index filename and each unique
shard filename to their SHA-256 hex digests. Hash the UTF-8 bytes of
`json.dumps(files, sort_keys=True)` with Python's default separators.
Changing the index or any referenced file invalidates previous evidence.
The graph and packed weight digests remain independent of shard layout.

The independent prefix compiler derives state from activation dependencies. Each causal grouped-query attention node retains its key and value producers. The decoder adapter does not author state lists. The shared compiler also accepts ordinary dense inputs independent of this adapter.

From the MuxRT root, run `python -m replays.benchmarks.graph_checkpoint HOST WORKER PATH_TO_PREFIX_PY CHECKPOINT EXPORTS`. Inspect the reference match field, aligned top-1 differences and distribution errors separately from native replay parity. Passing the export check alone does not establish deployment quality.

## Single-use activation fusion

The optional v1 field `silu_mul` maps a multiply node ID to the ID of its SiLU input. The planner only proposes a gate for two distinct row producers, a single consumer of the activation, and no retained activation state. Either operand order is valid. The graph and its hashes remain unchanged. The consumer must preserve the BF16 rounding after SiLU and before multiplication. Passing `--no-fusion` omits this field for paired tests. The rule establishes eligibility only. Hardware performance needs separate measurement.

## CUDA kernel timing

The optional collector uses CUDA 13 CUPTI activity records in a child process. It has no role in package execution or end-to-end timing. Point CUPTI_ROOT at a CUDA 13 installation containing include/cupti.h and lib/libcupti.so.13. CUDA_HOME supplies optional additional toolkit headers. Use a trusted local collector and a single-worker decoder package with a greedy plan on 16-row pages and capacity at least 32.

```sh
TMPDIR=$(mktemp -d)
g++ -O2 -shared -fPIC -I"$CUPTI_ROOT/include" -I"$CUDA_HOME/include" \
  axonmill/compilers/graph_activity.cpp -o "$TMPDIR/activity.so" \
  -L"$CUPTI_ROOT/lib" -Wl,-rpath,"$CUPTI_ROOT/lib" -l:libcupti.so.13
python -m axonmill.compilers.graph_profile "$HOST" "$PACKAGE" "$TMPDIR/activity.so"
```

The package directory contains deploy.json and mapping.json. Five requests use prompt IDs 0 through 15 and generate 17 greedy IDs. One complete warmup is excluded. Each measured request has one prefill step followed by 16 feedback steps. The default parser expects graph namespace symbols and single-stream execution. It rejects overlapping kernels, reported drops, missing step boundaries and inconsistent generated IDs. Mean span runs from the first embedding kernel through sampling. Gaps include all intervals between kernels in that span. The profile excludes host preparation, transfer after sampling and service latency. Use separate uninstrumented paired measurements before drawing performance conclusions.

For a single-session direct stream deployment with decode graph replay, add
`--decode-overlap --decode-steps 15 --trace-copies`. The diagnostic accepts
overlap within one decode step. Setup, prompt, step boundaries, sampling
completion and collector drop checks remain strict. The arithmetic of
each attention launch must agree with its graph node. The diagnostic cannot
be used for per-projection attribution, calibration or dispatch qualification.

Under `decode.mean_request`, `kernel_us` retains inclusive per-kernel time.
`kernel_union_us` counts each covered interval once. `overlap_us` counts
time with two or more active kernel records once, even for nested intervals.
`overlap_by_kernels_us` partitions that time by the sorted multiset of names.
The `kernel_fraction` and per-step `mean_gap_us` use the union. The latter
excludes inter-step gaps. Device timestamps can overlap slightly even for
dependent launches. Neither overlap nor kernel coverage measures achieved
speedup or SM utilization. Compare outputs and uninstrumented end-to-end
timings separately before changing an execution policy.


Add `--trace-copies` with the matching collector to record explicit CUDA
memcpy operations during each phase. The report gives mean copy counts and
bytes per measured request and the fraction of the GPU time span occupied
by kernels. A copy crossing a phase boundary makes attribution ambiguous
and fails the check. Copies can overlap kernels. This metric excludes
weight loading, the final result download and memory traffic inside kernels.
Unoccupied intervals alone cannot distinguish GPU launch gaps from host work.

### Correlate projection shapes with GPU time

Add `--verify-projections` to the profiling command above for a single GPU
and an unbatched greedy worker supporting binding traces. The profiler
disables worker diagnostics during sampling. It then runs one additional
untimed request without CUPTI and with `MUXRT_MEASURE_WORKER_STEPS=bindings`.
This preserves production terminal projection shapes. Generated IDs must
match and the per-phase node order must match the execution plan.

The verifier compares ordered projection symbols and template arguments
at each token boundary, including warmup. Missing, extra or incompatible
launches invalidate the report. Each entry in `verified_projections` sums
kernel time by phase, observed specialization and matrix shape, averaged
over measured requests. Node IDs and shapes come from the worker trace.
CUPTI provides durations and specialization names. Consecutive calls to
the same specialization cannot be distinguished independently by symbol.
The report excludes inter-kernel gaps from per-shape costs. It does not
estimate concurrent request latency.

### Qualify a cache of measured projections

The single-stream profiler can orchestrate MuxRT calibration on the target
GPU. Select a deployment with a packed linear projection and use its full
prompt block for the trial. Provide a new output directory for each run.

```sh
python -I axonmill/compilers/graph_profile.py "$HOST" "$PACKAGE" "$COLLECTOR" \
    --prompt-tokens 448 --decode-steps 15 --calibrate-projections "$NEW_CACHE" > trial.json
```

The control runs with tuning off. The trial uses an isolated temporary cache.
The worker tests eligible implementations on real requests with CUDA events.
The planner checks generated IDs against the control, restarts the worker in
reuse mode, and checks for missing measurements. Calibration sends 24
requests, followed by a separate 48-request run if any entries are missing.
Measurements already completed survive this restart. A partial result fails.

For an isolated gate experiment on a paired plan, append `--gates-only`
to calibration and reuse commands. The worker restricts timing to packed
gates, leaving ordinary linear projections at their defaults. A full prompt
block of at least 32 rows can carry its own three-way record when the input
width is divisible by 64 and the output width by 32. The profiler checks
that each group count matches its K tile count and that all three timings
are present on restore. One, two and four groups cover 8, 16 and 32 rows
per warp. Partial blocks use the device preference. The single-row choice
keeps its two independent candidates.
The profiler requires matching gate bindings and checks the measured
`split_gate` or `gated_projection` specialization. Both share one decision
per shape. An ordinary linear with identical dimensions has a separate
decision. Use `MUXRT_GRAPH_TUNING_SCOPE=gates` for the same scope in the
engine. Use a fresh cache directory for each calibration.

A separate CUPTI run checks actual kernel specializations after restart.
Every changed shape must lower total GPU kernel time per request by more
than 5% against the control. Unchanged dispatch or a failed comparison
leaves the destination absent. Inspect `qualification.accepted` in the JSON.
Only timing files are published. Do not deploy calibration work directories.
The checks compare greedy outputs on the supplied workload and kernel costs.
Run task quality tests and paired end-to-end timing separately.

For a joint prefill and decode run, use a worker that reports timing record
identifiers and add `--filter-regressions` to the calibration command.
The first independent measurement screens each dispatch. A failure in
either phase disqualifies the entire shape and operator family. The
optimizer copies the remaining opaque timing records to an empty staging
directory, then starts fresh processes with tuning in reuse mode. It checks
every retained decision, verifies that excluded shapes missed the cache,
and repeats the comparison against the control. It publishes only if at
least one dispatch changes and every changed dispatch still passes.
The report contains the initial `screen` and final `qualification` when
a subset is retested. Timing filenames stay local. Ordinary calibration
without filtering retains its all-or-nothing behavior.

The default threshold is strictly more than 5% lower elapsed kernel time.
Use `--minimum-gain 10` to require more than 10% in both rounds. The
threshold accepts integer percentages from 5 through 99. Higher thresholds
can deliberately leave useful candidates out of the final deployment.
Keep the report with the cache to distinguish an intentional miss from a
lost file in the SDK replay.

For independent follow-up measurements use `--reuse-projections "$NEW_CACHE"`
in place of `--calibrate-projections`. The report lists misses and restored
choices. To serve with those choices, set `MUXRT_GRAPH_TUNING=reuse` and
`MUXRT_CACHE` to the selected directory in MuxRT. No optimizer runs during
serving. A different GPU, package, driver or runtime needs fresh measurements.

## Checkpoint audit before a cross-engine benchmark

For a local, unquantized BF16 decoder exported above, run the following for each MuxRT package directory.

```sh
python -m axonmill.compilers.check_weights "$CHECKPOINT" "$PACKAGE" > "$AUDIT"
```

The checker reads the graph and actual bytes of weights.bin, validates their reported digests, checks that embedding and output projection sharing matches config.json, and compares every named parameter to the corresponding BF16 safetensors data. Only the two derived rotation tables are excluded from checkpoint equality. Their bytes are covered by the package digest. The audit requires source names, config.json and a single or indexed safetensors checkpoint. It does not certify forward semantics, derived table values, or runtime accuracy. Repeat after any package change. The JSON audit is a local reproducibility record, not an authenticated attestation.

For longer prompts, specify `--prompt-tokens 512 --decode-steps 15` to reproduce the 528-position capacity stress test. The profiler sends ascending token IDs. Current workers gather each prefill block in one launch with a 16-ID or 512-ID argument packet. Older workers issue one gather per 16 IDs or remaining fraction. The expected block sizes and gathers are checked against sampling boundaries. It counts all prefill blocks (including a possible partial final block) and reports the mean GPU time per block. For comparisons across block sizes, use each phase's `mean_request` fields.
The phase span covers the first kernel through the final sample of that phase.
It includes gaps between blocks or decode steps, and excludes the handoff
from prefill to decode. The inter-step gap measures those intervals separately.
Kernel duration and launch counts are summed within each request and then
averaged across requests. Counts identify repeated dispatch overhead even
when the individual kernels are short. The collector cannot attribute gaps
to specific host operations. The profiling prompts differ from the random tokens used for external timing.

## Screen measured prompt blocks

Use unmodified JSON reports from MuxRT's graph_baseline ABBA runner, with the
same release host, capture settings and device. The first report establishes
the comparison group. The normalized graph hash excludes only prefill_rows.
The selector checks both engines' repeatability and compares each engine's
generated IDs across candidates. Differences between engines remain visible.
Timing uses raw samples at the requested length. Peak memory covers both
process runs and every length. The lower of the reference peak and the
explicit memory budget applies.

```sh
python3 -I axonmill/compilers/select_prefill.py vllm-slots128.json vllm-slots512.json \
  --length 512 --min-decode 270 --max-mib 630
```

This exploratory floor in generated IDs/s separates memory scenarios for
the SmolLM2 BF16 experiment on RTX 5060 Ti. A 550 MiB ceiling selects 128
rows and 630 MiB selects 512 rows. Rebuild with the selected --prefill-rows
value for independent validation. The compiler default stays at 128. No
candidate is promoted by screening. Both still trail the reference in
decode and differ on seven generated trajectories.

### Check prefill width on one deployment

Use MuxRT's `graph_prefill --compare-rows` in both orders on the larger plan.
This isolates the request limit while keeping allocated session memory fixed.
To check the cost of deploying each limit, build two plans differing only in
prefill rows. Collect a reference ABBA replay and a projection-verified CUPTI
trace at the longest prompt for each plan, in control then candidate order.

```bash
python3 -S -m axonmill.compilers.compare_workers ab.json ba.json \
  --prefill-evidence abba-64.json abba-512.json activity-64.json activity-512.json > summary.json
```

The checker verifies actual block sequences including tails, output agreement
within each workload, deployment identities and device provenance. The synthetic
sweep, reference replay and profiler may use different prompts. Keep their
timings separate. This report cannot promote a default. Run `select_prefill`
for plan selection and `qualify_decoder` for the labelled release check.

### Check an installed mixed service

Run MuxRT's `.github/scripts/smoke-graph-suite.sh` against the two matching
archives and the [portable optimizer executable](strategies.md#portable-optimizer-executable). The resulting
report can be checked on a CPU-only system without importing the runtime.

```sh
python3 -S -m axonmill.compilers.check_mixed_graphs suite.json
```

Add `--require-stream` for new archive comparisons. This requires the
installed host to resume a generation, resume a split prompt and handle
a fresh request in one SDK process per frontend. The checker verifies
partial positions and token IDs against the original request and isolated
output, including the order of all five replies. Legacy reports without
stream receipts remain readable when the option is absent.

Both frontends must reproduce their isolated tokens and DDPM image digest
in four interleaved pairs on the same device. Each service uses one decoder
and one diffusion worker. The audit checks the resolved manifest identities,
unique scheduling turns, non-growing worker readings and observed CUDA
release at shutdown. These readings are endpoints, not memory peaks. This
functional check does not measure token or image throughput.

### Verify hardware dispatch

The packed eight-output layout may schedule successive prompt tiles against
the same output panel. The profiler recognizes `column_block<4>` when at
least 16 groups of 32 rows are needed, the reduction has at least 3072
features and the panel count fits CUDA grid Y. It shares the existing
block candidate slot with `narrow_block`. Both are distinct from the paired
prompt kernels. On restored timings the profiler checks candidate count
and slot before accepting a measured choice. Historical row-first workers
remain readable. Use `compare_workers --activity` on matched plans to
attribute the change to a specific projection shape.

The activity profiler also reports `mean_request.specializations` for CUDA
kernel symbols with integer template arguments. These measurements are a
breakdown of the kernel family totals. Adding the two would double count
the work. With a 512-row plan, profile 511 prompt IDs to exercise the last
partial group. The 30-layer BF16 test graph dispatches 30 grouped attention
kernels and 30 single-query kernels in prefill. A 512-ID prompt uses just
the 30 grouped kernels. Both use single-query kernels throughout decode.
This evidence records actual dispatch without importing the CUDA worker or
requiring a model-specific operator list in the profiler.

Screening also compares the ordered case IDs and lengths across reports,
including lengths outside the selected slice. Matching prompt hashes alone
cannot detect shifted sample labels.

### Separate weight setup from generation

The profiler accepts projection packing only before the first warmup
gather. It records setup.pack_projection.launches and kernel_us once per
process, outside both generation phases. An additional packing operation
during warmup or inference fails validation. This time covers the kernels
alone and excludes disk, transfer and other startup work.

For wider weights the profiler separately records
`setup.pack_projection_wide`. It reads each projection's optional
`staging_bytes` from the inspected layout offer and uses the BF16 matrix
extent to derive the number of load-time launches, including a partial last
stripe. The capture must match this count. The report's `packing` section
lists the number of staged weights, the largest temporary reservation
and the total logical bytes copied back. The work block is reused across
weights. These counters describe the layout plan. Measure process memory
and wall time separately. Regenerate the package mapping with the same
worker used for profiling when changing layouts.

Integer and Boolean template arguments are retained. For example, the
packed and row-major variants of tiled_projection are measured separately.
For the 512-ID test with paired gates, a worker supporting packed embedding
lookups packs 211 weights at startup, including the shared output projection.
With 15 feedback steps expect 2265 packed tiled projections and 450 paired
gate launches. Earlier workers kept the shared table in row-major order,
giving 2250 packed and 15 row-major tiled projections.

## Inspect iterative phase memory

The offline phase analyzer also works on a single observed execution phase
with no token axis. Run MuxRT's denoise_plan.py with --observations and
pass the result as data. No CUDA library or framework is imported.

```sh
python3 -I axonmill/compilers/phase_memory.py "$OBSERVATIONS" > phase.json
python3 -m unittest discover -s tests -p test_phase_memory.py
```

Each ordered node has an id, op and inputs, with optional reads, write and
reuse fields. Each output measurement carries the same id and a positive
byte count. The analyzer measures payload live through each last consumer,
including repeated inputs and skip edges. It excludes state writers,
cached values and the final result. The separate peak_aligned_bytes
estimate rounds each live transient to the MuxRT allocation unit of 256
bytes before summing. Its peak_aligned_at node can differ from peak_at.
Use --alignment 1 for raw sizes or another power of two for a different
target. Both estimates assume distinct outputs and omit fragmentation,
fixed slot padding, workspace, persistent state and device overhead. It cannot replace a device
memory measurement or determine the worker's admission budget.

The single-use list ranks intermediate tensors by output size. Edges from
state readers and source nodes are excluded. A large edge is a candidate
for further fusion analysis, not authorization to rewrite it. On the
240-node CIFAR-10 denoise phase the largest edge feeds 14,155,776 bytes from
unfold.n211 to gemm.n212, coinciding with the 18,364,416-byte peak.

## Isolate BF16 rounding from accumulated error

Use the node capture produced by MuxRT's graph_intermediates test build. It must correspond to this exact decoder.pt2. No engine code is imported.

```sh
python -m axonmill.compilers.node_error "$EXPORTS/decoder.pt2" "$CAPTURE" --accumulation-controls
python -m axonmill.compilers.node_error "$EXPORTS/decoder.pt2" "$CAPTURE" --details
python -m unittest discover -s tests -p test_node_error.py
```

Each run replays the source graph twice. One execution propagates Torch outputs through the graph. The first unequal tensor and the last row's maximum logit error come from that run. The second replay supplies captured native inputs to each Torch operator, isolating local differences. Counts cover all rows of each selected prefix. Projection dimensions are input features by output features. For RMS outliers the detailed report repeats up to four differing input rows at different batch heights with the same scale and epsilon.

The first run uses the arithmetic declared by the capture and checks the recorded predictions. Optional controls keep the native tensors, original prefix and weights fixed while changing the preferred Torch CUDA BLAS backend, reduced precision reduction and split-K permission. These are backend permissions, not a trace of each individual kernel choice. PyTorch 2.14 was tested on a single RTX 5060 Ti. Its cuBLASLt preference is experimental. Run this in a separate process from other Torch work because the preferences are process-wide. The context manager restores them on exit.

Keep captures outside Git. The test data includes prompt IDs and unredacted intermediate activations. The reader checks source and data digests, record order, shapes and the exact number of records. Only use trusted inputs. Scope is a single-block, unfused BF16 decoder with one token vector and dense outputs, not arbitrary Torch programs.

## Bounded weight reads

The prefix compiler only reads data. With a frozen input package it hashes the full BF16 file in 1 MiB chunks and seeks to causal mask rows on the same open file. It checks the declared file extent and rejects changes to size, modification time or change time during analysis. Use an immutable package for the entire workflow. Metadata checks alone cannot guarantee a consistent snapshot of a concurrently modified file.

The native MuxRT builder runs its trusted worker separately to derive the physical schedule and session reservation. Prefix plans still describe logical histories and optimizations. They do not assign temporary slots.

On Linux x86-64, three isolated Python 3.12 processes per revision compiled the same 269,038,208-byte SmolLM2-135M-Instruct graph package with `--greedy`. Peak RSS in KiB was 280320, 280192, 280196 at b3a8def and 19616, 19664, 19736 with bounded reads. All six output files were byte identical. This measures the offline compiler process only. To repeat with a fresh output path per run, from the AxonMill root run

```sh
python -I -c 'import resource,runpy,sys; sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name="__main__"); print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)' \
  axonmill/compilers/prefix.py "$BASE" "$OUTPUT" --greedy
python -m unittest discover -s tests -p test_prefix_plan.py
```

## Auditing standard ONNX aliases and shared CUDA kernels

A tied table may be exported under the output head name. The decoder audit accepts either alias only for the shared embedding and output operand, then compares BF16 bytes and shape against the original embedding. It recognizes the two half-width rotary source names after import and verifies their operand positions. The derived tables are counted separately from checkpoint parameters.

The activity reader accepts the original graph namespace and the shared CUDA projection and BF16 detail namespaces. It keeps template arguments such as the row binding type or staged attention flag. A graph type appearing only in the argument list cannot identify a kernel. Collection still rejects dropped records, overlapping intervals and incomplete generation turns.

```sh
python -m unittest discover -s tests -p test_check_weights.py
python -m unittest discover -s tests -p test_graph_profile.py
```

## Optional paired gate projection

For an append-safe BF16 graph, generate a control and a paired candidate using a fresh destination for each command.

```sh
python -m axonmill.compilers.prefix "$BASE" control.json --greedy --prefill-rows 512
python -m axonmill.compilers.prefix "$BASE" paired.json --greedy --prefill-rows 512 --pair-projections
```

The candidate adds a list of product IDs under `paired_gates`. Each ID also occurs in `silu_mul`, which identifies the activated branch independently of operand order. The two linear operators must consume the same activation, yield equal shapes, and have one reader each. The intermediate values cannot be persistent. The native inspector owns layout selection. AxonMill reads the
`projection_layouts` v1 offer from the unplanned base's `mapping.json`.
For each right-hand constant, `weights[id].paired_gate` must be true.
The planner does not derive eligibility from device alignment, shared
memory limits or the names of other consumers. The worker independently
checks the candidate during packaging and load. The offer only applies
to the matching graph and weight digests. When an older base has no offer,
the planner warns and retains individual projections. Reimport the source
with an updated builder to enable pairing. A stale or malformed offer is
an error when pairing is requested. Full replay and ineligible branches keep the existing schedule.

Run both plans with the same compatible native worker. Compare logits, memory reservation and phase timings before choosing a plan for deployment. Pairing is opt-in because register and bandwidth costs vary by device and shape.

### Screening against an external engine

Use `--require-reference-gains` on matched graph_baseline reports to
require strictly lower median first-ID and remaining-ID latency at the
requested length. Both medians are recomputed from the paired samples.
Every generated sequence must match the reference across the whole panel.
The selector reports differing case IDs for this length separately from
the total. No feasible trial produces JSON with null trial_prefill_rows
and exit status 1. Run separately for every target length.

This assumes the producer verified the BF16 settings and checkpoint.
It screens candidates for further testing. It cannot establish task
accuracy or a release margin. For example, on the RTX 5060 Ti Qwen3
0.6B block reduction report, 16-token first-ID speedup was 1.565x but
decode was 0.786x and seven of 24 sequences differed across the panel.
The strict screen returned no trial at 16, 128 or 512 tokens.

### Greedy sampling across CUDA blocks

For large single-row vocabulary scans the CUDA device plugin can emit
`muxrt::cuda::greedy::argmax<true, __nv_bfloat16>` immediately before
`graph::argmax_token`. The first kernel produces one choice per warp.
The second reduces the partials and writes the token. Only that second
launch closes a turn. The profile reports both kernels separately and
sums their per-step times as `mean_sampling_us`. This also covers older
workers with one launch. Inter-kernel gaps remain in the span. A scan
without its matching reduction or a dense FP32 launch fails validation.

### Bind each mapping to its own graph

A prefix v1 proposal names the unplanned graph and the BF16 weights.
Read the base mapping once and validate both digests before taking any
projection offer from it. This also applies to forced replay and plans
without paired projections. Standalone analysis can still read a base
with no mapping. If a mapping exists, it must bind both identities.
Regenerate older source-name-only mappings from the original graph.

The inspection and final mappings must identify the graph with its
prefix policy applied. Check that graph digest separately from the
proposal's original graph digest. The weight digest stays fixed through
all three stages. Re-read the published weight bytes before promoting
the temporary deployment. Unknown fields now fail at the MuxRT v1
import boundary. Keep page_rows under engine control.

MuxRT records the paired Torch Export and external-data ONNX opset 23
check in replays/evidence/graph-checkpoint/plan-binding.json. On the
528-position BF16 export both inputs produced identical plans, native
deployments and 16 generated IDs for a 512-token prompt.

### Screening two resident decoder graphs

MuxRT's native resident replay alternates a single prefill and individual
decode turns between two independent packages on one CUDA device.
The first run keeps the sum of both fixed grants. The second deducts
one 192 MiB context allowance from the shared process only. Both keep
the original per-model session budgets and driver headroom. Read
raw JSON or gzip-compressed JSON in this order.

```sh
python -S -m axonmill.compilers.resident_graphs plain.json reduced.json
```

The auditor verifies the package and probe identities, order and count
of serial turns, active pool backing, worker memory readings, matching
reference IDs and the remaining output after each cancellation. Each
run uses separate/shared/shared/separate process order. The summary
compares adjacent trials in both directions. Throughput counts the
first generated ID and all feedback IDs for both requests divided by
total timed pair duration. The nearest-rank p95 uses pair completion
times. Phase times sum the individual RPC durations per model before
taking the median. They exclude time spent serving the other model.

The speed flag requires better pair median, p95 and throughput in
both directions at both grant sizes, with no increase in either
model's median phase times. The memory flag requires lower summed
driver readings in both reduced-grant comparisons. These are screening
signals only. A live host must own admission, device reservations and
the joint lifetime before enabling a shared process. An individual
session failure does not imply isolation from a process or GPU failure.

### Checking a deployed decoder pair

MuxRT owns the two live slots, joint worker lifetime and fixed grant.
AxonMill can audit an explicit group after a service replay.

```sh
python -S -m axonmill.compilers.check_resident plain.json.gz reduced.json.gz GROUP service.json
```

Use the same scalar packages and order as in the resident experiment.
The checker rebuilds each scalar plan digest from the deployed graph,
state and execution plan, hashes both weight files and verifies the
group envelope. It checks two prompt lengths per task, a second pair
with interleaved service turns, and the reference IDs at the original
trial length. The service probe records the host and grouped worker
separately. The new process and budget require fresh performance tests.
This check neither starts a service nor selects an online policy.

### Separating SDK session switches from a worker change

MuxRT graph_layouts with `--isolate-switches` completes the normal ABBA
panel first. An additional pass sends each request twice on the same SDK
session. The second request uses a fresh generation with the same input.
Both turns must match all 17 IDs from the normal panel. Both directions
and every prompt length must include the extra pass when enabled.

For each phase, compare_workers computes the first duration minus its
immediate repeat. It takes the median after a logical slot change and
subtracts the median after staying in the same slot. A separate MuxRT
graph_switches run uses the same package in both slots. In one condition
both slots refer to one process. In the other each has its own process.
Both processes stay loaded. Supply the resulting JSON via
`--switch-control` alongside the original and reversed worker reports.
The optimizer checks hardware, host, SDK, graph, package, worker, input
range and output IDs before comparing those two conditions.

On RTX 5060 Ti the same binary and same SmolLM2 BF16 deployment showed
104 to 128 µs of additional first-ID time when switching SDK processes.
This includes host scheduling and device state effects. It does not
identify the CUDA context switch cost alone. The repeat ratios are
diagnostic only. No correction is subtracted from the original samples
and no optimization plan is admitted on this evidence alone.

### Paired prefill warps

Treat paired_prompt as an eight-output packed layout when matching
calibration records. Validate at least 96 rows, a multiple of 32 output
columns and complete reduction groups. Widths divisible by both 192
and 256 can compare 12 against 16 tiles. Other widths divisible by 256
and at least 1024 can measure 8 against 16. Only a restored third
candidate may use 8 tiles. A third timing is invalid on all other
shapes. Older two-choice workers remain readable. Keep these shape
keys distinct from ordinary packed projections.

The paired-depth replay on RTX 5060 Ti used a 128-row block with
1536 inputs and 576 outputs. The restored 12-tile default won against
the block kernel and the 16-tile alternative. No replacement timing
records passed the independent 5 percent filter. During the 512-token
probe the matching projection work fell from 1792.48 to 1730.11 µs.
The four decode steps retained their original projection bindings.

For decoder worker and plan comparisons, compare_workers now reports
`order_effects` for each direction and prompt length. Each group of four
requests runs in ABBA order. The block comparison sums the two durations
per worker, reverses the slot labels for the second replay and reports
the ratio of medians and the number of block wins. The first and second
slot statistics always refer to actual arrival order. These diagnostics
leave the strict majority of paired wins in `repeated_improvement`
unchanged. On the paired-depth replay the first slot won all 24 prefill
pairs per panel. Neither phase passed the repeated improvement gate.

For the MuxRT paired-prompt replay on RTX 5060 Ti, compare_workers with
--activity matched four changed projection shapes and no decode changes.
At 512 prompt tokens their combined duration fell from 8375 to 7696
microseconds. The two graph packages improved first-token latency at
96, 128 and 512 tokens in both orders. The full panel including 16
tokens did not pass repeated improvement. Keep that result separate
from the kernel timings.

### Decode handoffs and CPU placement

MuxRT owns CPU affinity and execution. AxonMill reads measurements offline.
Use graph_profile.py with --worker-turns and a diagnostic worker built by
MuxRT graph_turns. Align worker markers to CUPTI timestamps. For each
adjacent decode pair, split the gap from argmax completion to feedback
start into sample transfer, reply preparation, round trip, preparation
and launch. The round trip includes IPC, wakeups, scheduling and parsing.
Exclude warmup and the initial prefill handoff. Never rank production
workers using instrumented timings.

Run `python -m axonmill.compilers.select_placement /absolute/screen.json`
on each uninstrumented MuxRT --screen-placement report. Compare each
candidate to inherit in both orders at every length. Require matching
tokens and masks consistent with the policy, faster decode, no increase
in median first-token latency, worst remaining generation time or sampled
peak memory. Rank survivors by minimum decode speedup. Keep inherit if
none survive. Use the same launcher affinity and native placement for
quality and baseline qualification.

On RTX 5060 Ti with SmolLM2-135M-Instruct BF16 the ONNX package selected
compact (minimum 1.1048x decode). The Torch package retained inherit after
one short prompt group regressed in first-token latency. These are local
single-stream recommendations. Recheck after changing the package,
host, CPU availability or concurrency. See MuxRT
`replays/evidence/graph-checkpoint/worker-turns` for both panels.

### Decode attention by context length

The direct_attention<64> kernel reads values directly and holds up to four
scores per lane in registers. The activity reader checks the head width,
one query per block and the 128-token upper bound. It records direct_width
separately from staged_width and includes the kernel in causal_attention
totals. The original symbol remains in specializations. The batch auditor
allows this launch only within the count of eligible unbatched tails.

When matching a worker comparison with a profile, use the comparison's
graph_sha256 against the profile's plan_sha256. The former is the historical
SDK name for the physical plan digest. The profile also has graph_sha256
for the graph object alone. Compare this field between profiles separately.

The activity reader checks one causal attention launch per exported
causal_gqa node at each decode position, including warmup. Each entry in
`decode_attention` gives the visible context including the current row,
head width, staged head width (zero for direct reads), launches per step
and mean kernel time in microseconds summed over matching nodes.
A 128-wide staged kernel processes two 64-column value slices within one
launch. The reader accepts the earlier boolean specialization for 64-wide
heads and checks current numeric specializations against the graph.
A third kernel argument of 512 reports `softmax_threads=512` for a single
query with staged width 64 or 128 and a visible context of 192 to 1024
rows. This is the block size. The two reductions still use one warp.
Zero selects the previous normalization path. Hardware with insufficient
shared memory can still choose direct reads. The reader checks the
visible length and the number of tail queries during prefill as well.
A missing launch, unexpected width or unstable binding at a repeated
position invalidates the profile. Prefill is accounted separately because
its grouped rows and tail can use different launches within one layer.

With Qwen3-0.6B on RTX 5060 Ti, the initial 128-row threshold trial
used a 120-token prompt and 15 decode steps. Its trace
exposed direct reads at contexts 121 through 127 and staged reads at 128
through 135. Later trials enabled staging on shorter contexts for 128-wide
heads. The engine decides based on device capacity. The profiler
does not assume a fixed crossover when interpreting other hardware.

### Device-dependent projection choices

Graph workers with the v2 projection cache select their default grouping
from the output grid size and the number of streaming multiprocessors.
Candidate zero is that device's preference. Do not assign a fixed kernel
name to an index across devices. Eligible single-row shapes can have
three load depths. Full prompt projections with 64 or more rows and
32-aligned output widths can have tiled, 32-row and 64-row variants.
The profiler matches the row group count in the block launch against
CUPTI and accepts the older ungrouped symbol for earlier workers.

The first calibration run may finish before the last timing event is
consumed for a three-candidate shape. The existing 48-request retry covers
that case. Selection still needs a separate comparison against the default.
For Qwen3-0.6B BF16 at 512 prompt tokens on RTX 5060 Ti the new default
was retained on every measured shape. The profiler published no cache.

### Optional residual addition and RMSNorm fusion

Use `--greedy --fuse-residual-rms` with one or more sessions. The `residual_rms`
map binds an RMS node to the immediately preceding addition of two row
tensors. The sum must also feed later additions. No other readers are
supported. Both outputs must be transient and outside the terminal
suffix. The ungrouped feature width must be divisible by four and at
most 1024. Grouped RMS, persistent state and rotary folds are excluded.
The logical graph and weights stay intact. The worker owns both output
buffers and must reproduce BF16 addition before normalization.

Keep the control plan identical except for this option. Compare both
orders using `graph_layouts --compare-plans 16 128 512 --token-start 1024`.
Run `python3 -m axonmill.compilers.compare_workers forward.json reverse.json`
to validate the same worker, logical graph, weights and outputs with
reversed plan IDs, node counts and session reservations. The result is a
repeatability check. Use independent prompts for deployment selection.

### Optional RMSNorm and rotary fusion

Use `--fuse-rms-rotary` on an append plan with a compatible MuxRT worker.
The optional `rms_rotary` map binds a rotary consumer ID to its RMS producer
ID. The producer must have one use and no retained history. The scale and
both tables must match the same 64 or 128 channel group. The original graph,
weights and normalization epsilon are preserved. Replay and unsupported
patterns receive no entry. Omit the flag for a control package.
`--no-fusion` conflicts with this flag.

Compare both packages on the same worker with the MuxRT graph_layouts
`--rms-rotary` panel. Check complete diagnostic logits and generated IDs
before using paired latency measurements. On an RTX 5060 Ti the 512-token
Qwen3-0.6B BF16 prompt benefited more than the 16-token prompt. This option
stays opt-in pending workload-specific qualification and reference checks.

### First differing greedy decision

Run MuxRT graph_scores on a captured-length ABBA report to collect raw
scores at the first divergent ID for each differing prompt. Analyze offline:

```sh
python3 -I axonmill/compilers/score_differences.py baseline.json scores.json --source "$CHECKPOINT"
```

Without --source the analyzer uses only the Python standard library. It
checks both repeated trajectories, prefix identity and the top candidate
order, including first-ID ties. The lead is the best score minus the second.
The rival gap uses the ID chosen by the other engine and is null when absent
from the retained candidates. The optional CUDA control recomputes the shared
prefix with the audited local BF16 Transformers checkpoint without caching.
These observations diagnose numerical drift on selected cases. They do not
estimate accuracy or relax reference qualification.

### Fused append activation audit

Run MuxRT graph_prefix_capture on the exact plan and a matching Torch export.
From the AxonMill root run the following command with the private capture.

```sh
python3 -m axonmill.compilers.append_error decoder.pt2 "$CAPTURE"
```

Version 2 records include absolute row offsets and physical node indices.
The reader verifies the program and value digests, validates row order and
reassembles cached history through the divergent step. Only the final logit
row is compared. Interior expressions of fused operators are replayed in
Torch and checked at their materialized output. Local errors use captured
operands. The three independent control graphs start from tokens and weights
alone. They split ordinary RMSNorm into eight-row chunks, pad masked future
attention rows to a power of two, or apply both changes. Each control counts
differences across physical outputs. These diagnostic shapes test sensitivity
to arithmetic order and do not change the reference engine or release gates.
Keep input tokens and activation files private.

### Labelled choice quality

Use MuxRT graph_quality with frozen prefixed single-token questions, an
unfused deployment, a fused deployment and matching weight audits.
The score command only needs the compressed label file and answer report.

```sh
python3 -I axonmill/compilers/choice_quality.py labels.json.gz answers.json --require-parity
```

The checker binds the panel and tokenizer, checks both package identities
and reference settings, and counts every invalid choice as incorrect.
It reports lost and gained questions separately from different wrong
answers. With --require-parity it exits 1 if fusion changes any answer
or if the fused score falls below the reference total. A pass applies
only to this panel. Keep the independent decode and throughput checks.

### Diagnose differing choices

Collect the raw top eight logits with the same MuxRT graph_quality
arguments and append `--diagnose answers.json`. Keep the exact answer
file, including its original formatting. The diagnostic checks all
positions at which any of the three configurations disagrees. It rejects
a different deployment, runtime, order-dependent score or changed winner.

```sh
python3 -S -m axonmill.compilers.choice_differences labels.json.gz answers.json scores.json
python3 -m axonmill.compilers.choice_differences labels.json.gz answers.json scores.json \
  --control "$CHECKPOINT" "$PANEL"
```

The first command checks score order and token IDs, then reports each
winner's lead over the runner-up and the competing engine's choice.
A null rival gap means the competing token fell outside the top eight.
The optional CUDA control verifies the local checkpoint, configuration
and original panel, then runs a full BF16 prefix with eager attention
and no KV reuse. Its matches describe disagreements only. Ground truth
still comes from the frozen labels. Keep score tracing separate from ABBA
timing. Do not use these per-question results to tune the answer selection.

### Worker changes across decoder graphs

```sh
python3 -S -m axonmill.compilers.compare_workers first.json reverse.json \
  --peer-graph peer-first.json peer-reverse.json
```

Each pair must reverse the same two workers on one fixed package.
The two pairs must use distinct graphs and manifests with the same weights,
host, SDK, hardware description, prompt pattern, lengths, output IDs,
top-eight digests and short full-logit diagnostic. A phase qualifies only
when both orders on both graphs meet the existing speed and win criteria.
Graph identities can differ because of physical plans. This comparison
cannot establish importer provenance or attribute speed to a frontend.

### Joint BF16 decoder screen

From the AxonMill root, use MuxRT graph_quality and graph_baseline on the
same fused deployment with capacity 640 and capture lengths enabled.

```sh
python3 -S -m axonmill.compilers.qualify_decoder labels.json.gz answers.json abba.json --require-pass
```

The tool checks both reports against the same deployment, host, SDK,
tokenizer, device description and reference configuration. Only the
generation length changes. It recomputes scores and medians from predictions
and ABBA samples. Each of 16, 128 and 512 input tokens must reach 1.00x
first-token speed and 1.00x decode speed with no peak memory increase.
Policy `decoder-parity-v3` checks both phase ratios in the pooled panel
and separately in the first two and last two ABBA runs. Each order uses
eight paired cases per length. The checker derives all medians from raw
samples and ignores the producer’s summaries. Equality passes.
The fused and plain answers must match. Every question answered correctly
by the reference must remain correct, even when the total improves.
Random prompt ID differences remain visible separately.
With --require-pass, exit 1 rejects a measured candidate and exit 2 signals
invalid inputs. This single-stream screen uses first-token latency as a
prefill proxy. Release still requires direct throughput and wider task tests.

### Prefill attention bindings

graph_profile.py now reports prefill_attention alongside decode_attention.
Each record identifies the starting token, row count, head width, queries
per work group, compile-time width (zero for a generic kernel), launch count
and total kernel microseconds per request. The profiler checks the CUDA
specialization against each causal node, including prompt offsets, residual
rows and the 1024-token grouped-kernel limit. It rejects missing, extra,
wrong-width or unstable launches. Legacy grouped kernels retain width zero.

To distinguish a specialization gain from a tail scheduling change, replay
129 input tokens with three decode steps on both workers. For a 512-row
prefill limit and 128-channel attention the first 128 rows should be grouped
and the final row should have a separate launch. Keep elapsed SDK and external
baseline measurements independent from this instrumented replay.

### Eight-output CUDA projections

For single-stream append graphs the device may pack an eligible weight into
eight-output panels at load time. The package still contains standard BF16
weights. Use graph_profile.py with --verify-projections to correlate the
native dispatch and the CUPTI symbol. A narrow_projection launches one warp
per eight outputs during single-row generation. A narrow_prompt or
narrow_block reassembles two adjacent panels for multiple rows.
The profiler keeps timing records for this layout separate from standard
panels and paired gates of identical dimensions, including when filtering
regressions. Compare candidates on the same device and retain the exact
output and quality checks when replacing a worker.

The profiler accepts eight-output layouts for input widths of at least 512
divisible by 192 or 256. It checks the selected load depth against the
actual channel count. The four-tile single-row kernel and the deeper
12- or 16-tile alternatives share the same weight bytes. Older 8-tile
traces remain valid only for the original widths.

For a one-row projection, depth 32 requires exactly 512 inputs and depth
36 requires exactly 576. Each spans the complete reduction. A 512-input
worker offers depths 4, 16 and 32 in that order. Only a restored timing
record can select 32. For 576 inputs the candidate depths are 36, 12
and 4 when the grid has at most four eight-output warps per SM. Larger
grids use 4, 12 and 36. Use the reported multiprocessor count to
validate the candidate index and median count before comparing a restored
kernel with CUPTI. Legacy two-choice records remain readable for their
original kernels. Recalibrate when the worker hash changes.

For a short prompt or a final block of 2 through 31 rows, a worker may
offer a second load depth on sparse grids. The profiler accepts 24 tiles
for a complete group of 384 input channels or 32 tiles for multiples of
512 that do not support 24. Each increment is 16 BF16 features. It checks
the actual row count, symbol and restored candidate against the two event
medians. Candidate zero retains the original 12 or 16 tiles. A missing
cache never selects a deeper specialization. Calibration groups tails by
their actual number of rows, so a 144-token request on a 64-row plan can
reuse the same decision as a 16-token request. Use --filter-regressions
to independently screen every changed shape before publishing a cache.
The 5 percent kernel threshold does not establish a request-level gain.

For a worker change, keep the package and SDK fixed. Use MuxRT
`graph_layouts --compare-workers 16 128 512 --token-start 1024` with
control first, then repeat with candidate first. From the AxonMill root run

```sh
python3 -m axonmill.compilers.compare_workers forward.json reverse.json
```

The two inputs must report opposite worker identities and matching
hardware, SDK, host, manifest, weights, memory, prompts, diagnostic logits,
generated IDs and top-eight score digests. AxonMill checks all 24 alternating
pairs per length and recomputes each reported median. It evaluates time to
first ID and subsequent 16-ID throughput separately. A phase passes the
repeatability check only if every length in both orders has a speed ratio
above one and a strict majority of faster pairs. This check does not
establish accuracy or performance against an external engine.

## Plan temporary storage after lowering

With a matching MuxRT importer, use one command to inspect the initial
proposal, place transient buffers, then publish the verified final plan.
The input can also be a Torch export or ONNX file. A source file still
requires a temporary normalized base.

```sh
python3 -I axonmill/compilers/prefix.py base optimized --muxrt "$HOST" \
  --greedy --prefill-rows 512 --pair-projections --fuse-rms-rotary \
  --compact-diagnostics --max-session-mib 15
```

Use `--pack-scratch` alone to retain the original diagnostic block size.
Both choices require greedy append. The importer uses `--inspect-plan`
or [grouped inspection](strategies.md#retain-a-control-when-exploring-alternatives)
to read the base and return a v1 manifest and mapping without staging
a second weight file for the trial. AxonMill checks the graph, proposal,
batch size, state groups and bounds. The final import rechecks all weights
and enforces the budget before publication. The 15 MiB example applies
to the tested 528-row SmolLM2-135M BF16 graph. Its compact diagnostic
tile covered six rows. The inspection and prior deployment-based path
yielded identical final plans.

### Reuse an existing deployment

Using a matching MuxRT graph importer and worker, create a greedy prefix
deployment and keep its proposal. The next commands use the AxonMill project
root and the unplanned base package. The deployment must have matching
prefill and decode nodes. The optimizer reads only data files.

```sh
python3 -m axonmill.compilers.prefix_memory fast fast/prefix-plan.json packed.json
"$(dirname "$HOST")/axonmill-graph" --muxrt "$HOST" base packed --plan packed.json
python3 -m axonmill.compilers.prefix_memory fast fast/prefix-plan.json compact.json --compact-diagnostics
"$(dirname "$HOST")/axonmill-graph" --muxrt "$HOST" base compact --plan compact.json
```

The worker reports aligned byte bounds in mapping.json after operator
selection. The optimizer checks the original plan and hashes, excludes
state writers from reuse and keeps inputs live through the last consuming
operation. The slot indices refer to transient outputs in physical order.
The consumer recalculates sizes during inspection and runtime binding.
The default command retains all diagnostic rows. It rejects layouts that
would exceed the original total scratch capacity.

The optional compact mode packs a single terminal BF16 logit row first,
then fits as many rows as the selected slot permits, up to the previous
diagnostic limit. It keeps the production prefill limit and all requested
logits. Full diagnostic runs can take more turns and use different kernels.
Check the resulting logits and generated IDs before adopting a candidate.
On SmolLM2-135M-Instruct and Qwen3-0.6B, packing alone tied the original
reservation. Compact diagnostics reduced the respective session budgets
from 4 to 1 MiB and from 77 to 59 MiB for the tested shapes.

## Inter-step timing

Use graph_profile.py with --prompt-tokens 121 --decode-steps 16 and
--verify-projections to sample both sides of a 128-token boundary.
Each phase reports step_gaps across measured requests. A sample runs from
the end of argmax_token to the start of the next step in the same phase.
Warmup, phase transitions and request boundaries contribute no samples.
Classify by whether the following step launches map_pages at least once.
The interval excludes that kernel and includes any service, scheduling and
device delays. It cannot establish the cost of page allocation by itself.

Counts and totals cover all repeats. Divide the sum of both total_us fields
by measured_requests to recover mean_request.inter_step_gap_us. Empty groups
omit percentiles. P95 uses nearest rank. Check counts before comparing tails.

### Verify page directory launches

For single-stream greedy decoders with one paged group per state, add
`--verify-page-maps deferred` when profiling the direct first-run worker.
Use `--verify-page-maps eager` for its predecessor. The audit derives the
expected launch count from the state groups, prompt block lengths, and
16-row page boundaries. It checks every turn, including warmup. A write
within a partial page needs no mapping. An allocation of several consecutive
pages uses one launch per group. In deferred mode the first run uses none.
The first extension must publish the whole directory in one call per group.
The report records verified_page_maps separately for prefill and decode.
This counts kernels. Verify tensor values and rollback independently.

## Decoder weight audit

Run `python3 -m axonmill.compilers.check_weights "$CHECKPOINT" "$PACKAGE"`
after importing an unquantized BF16 decoder. The audit
reads the native weight file once in graph order. It compares checkpoint
parameters bit for bit and hashes the same buffers in blocks of at most
4 MiB. Derived rotary tables contribute to the package digest and must
match the graph operands. Their numerical values require separate model
validation. The audit rejects changes to the open file or a replacement
at the package path during verification. The checkpoint shard hashes
remain independent of the native package digest.

## ONNX external weights

Both export_decoder and export_denoiser accept --external-data and
--no-external-data. The default switches to separate storage when the sum
of exported state and lifted tensor sizes reaches 1 GiB. Parameters and
persistent buffers come from the exported state dictionary. The writer
resolves nonpersistent buffers and lifted tensor constants from the
exported constants table. Each save starts with fresh initializer and
node tables, so a single writer can emit inline and external variants.
This estimate can count shared weights twice. The writer still stores each distinct parameter view once.
It streams parameter bytes before creating the model protobuf, keeping
shape constants inline. Each initializer references an offset and length
in the adjacent SHA-256-named .data file.

Copy the graph and its referenced file together. check_standard_onnx reports
the graph digest and external file digests separately. Its audit checks
AxonMill's own export layout before reference execution. For each adjacent
content-addressed file the initializer ranges must cover the entire file in
order, with exactly the size implied by each shape and dtype. A name whose
digest differs from the file contents fails even for a same-size replacement.
A third-party ONNX file can use other legal layouts outside this export check.
The digest checks consistency and does not authenticate the producer.

Exporting updated
weights leaves older weight files in place for other graphs that use them.
This change addresses serialization size. Torch capture, independent replay
and runtime memory limits still apply.

### Export without an intermediate Torch archive

Use --onnx-only with either exporter when downstream builds only need ONNX.
It validates the captured Torch program in memory and skips writing the .pt2
archive. It leaves existing archives untouched. The default still emits both
formats. Use separate output directories for unrelated exports.

```sh
python3 -m axonmill.compilers.export_decoder "$CHECKPOINT" "$EXPORTS" --capacity 64 --onnx-only
python3 -m axonmill.compilers.export_denoiser "$DDPM" "$EXPORTS" --onnx-only --external-data
```

SmolLM2-1.7B-Instruct produced a 387-node native graph with the same graph
and weight digests as an independent Torch import. DDPM CIFAR-10 passed
three comparisons against the original forward with maximum absolute
error below 0.000002. These probes check export fidelity. Downstream CUDA
generation still needs an independent numerical comparison.

## Device controls for an append capture

Use the same private version 2 index, values.bin and decoder.pt2 for each
run. The reference device affects the independent calculation and the
operator replay on captured inputs. The native activations stay fixed.

```sh
OMP_NUM_THREADS=4 python3 -m axonmill.compilers.append_error "$PROGRAM" "$CAPTURE" --reference cpu --cuda-linear
python3 -m axonmill.compilers.append_error "$PROGRAM" "$CAPTURE" --reference cuda-default
python3 -m axonmill.compilers.append_error "$PROGRAM" "$CAPTURE" --reference cuda
```

The default cuda profile selects cuBLASLt and disables reduced precision
reduction and split-K. cuda-default inherits the process settings. The CPU
profile works without CUDA when --cuda-linear is omitted. Its linear_fp32
control promotes only aten.linear operands to FP32 and casts the output
back to BF16. The optional linear_cuda control moves only those BF16
operations to CUDA, including linear nodes internal to fused instructions.
Both controls propagate their own results through the remaining CPU graph.

Check reproduces_baseline and candidate_scores before attributing a mismatch.
first compares against the end-to-end reference. first_local feeds native
operands to the reference operator, so an upstream difference alone cannot
trigger it. Interior nodes of a fusion have no independent capture and are
recomputed as a group. Counts cover observed elements, including only the
last row at the output. A change in winner under one control establishes
sensitivity for that input and does not prove uniqueness of the cause.

## Checking observed batch widths by phase

Use a single-worker graph_batch report for forward inference. Its
operator_widths keys combine the phase with the physical operation.
For each key the report takes the minimum peak across individual nodes
in the phase, then the minimum across workload replays. A zero means
at least one node did not share a launch in at least one workload.

```sh
python -m axonmill.compilers.select_batch "$REPORT" --max-session-mib 4 \
  --require-shared prefill.rms prefill.rotary prefill.add decode.rms decode.rotary decode.add
```

Select the names in the actual lowered plan. A fused node can appear as
decode.rms_rotary. A requested operation must be present in every variant.
An eligible width above one must have reached that width for every
requested key in **each** timed workload's separate binding replay.
The selector checks each trial's binding_widths against its request count,
candidate widths and operator set, then recomputes the summary. Regenerate
older forward reports before using --require-shared. They remain usable
for timing and memory selection without this option. Compare-worker
reports are excluded from selection. Diffusion uses its own diagnostics.

Full-logit traces can split prompts into smaller blocks. Their
diagnostic_operator_widths describe that execution only. In the SmolLM2
test with one-row diagnostic blocks, decode peaked at three while both
workloads reached four with normal blocks. The strict two-phase policy
therefore selected four under a 4 MiB session budget. Observed peaks
cannot predict sustained occupancy under other traffic.

## Temporary slot placement cost

For phases of at most 4096 nodes, each temporary has an integer mask
covering its producer through its last reader, inclusive. The planner tests
each slot with bitwise intersection and reserves it with union. Reuse the
masks across all four orderings. The cutoff bounds the raw mask payload
to 2 MiB for a fully transient phase, plus Python object overhead.

[CPU samples](../evidence/phase-memory-masks.json) compare the interval
implementation at d085a6f with masks on CPU 3, Python 3.12. Use the
inputs below plus the 454-node SmolLM2 ONNX prefill graph. Alternate
baseline-first and candidate-first for two warmup and twenty measured
pairs, averaging 30 pack_bounds calls per side with perf_counter_ns.
Exclude file reads. Compare every return to the baseline including slot
IDs. All four placements matched in every call.

| Phase | Interval median (ms) | Mask median (ms) |
|---|---:|---:|
| SmolLM2 Torch, 394 nodes | 0.638 | 0.461 |
| Qwen3, 368 nodes | 0.633 | 0.445 |
| DDPM CIFAR-10 joint, 214 nodes | 0.516 | 0.349 |
| SmolLM2 ONNX, 454 nodes | 0.811 | 0.580 |

Larger phases retain the ordered interval implementation.
Each slot stores disjoint inclusive lifetimes ordered by producer index.
For each candidate, binary search finds its insertion point. Only the
previous and next lifetimes can overlap it. The final reader still needs
the old value while writing its own output. Inserting into a Python list
can still move later entries. The four candidate orders, tie breaking,
256-byte rounding and dense slot numbering are unchanged.

[Local CPU samples](../evidence/phase-memory-packing.json) compare
pack_bounds at a8ca87c and the ordered implementation on Python 3.12.
Use the inspected prefill nodes and scratch_bounds for the two decoders.
For DDPM use the joint trace with the transient sizes extracted by
scratch_slots. Exclude file reads, alternate call order for two warmup
pairs and twenty measured pairs with perf_counter_ns, and compare the
returned byte count and every slot ID after each call.

| Input | Nodes | Before (ms, median) | Ordered (ms, median) |
|---|---:|---:|---:|
| SmolLM2-135M-Instruct (pt2-default) | 394 | 3.593 | 0.651 |
| Qwen3-0.6B (qwen-default) | 368 | 2.858 | 0.624 |
| DDPM CIFAR-10 (joint) | 214 | 1.750 | 0.515 |

All three layouts matched. These timings cover only the offline placement step.

## Virtual nearest upsampling for denoisers

The optional --nearest-views flag on axonmill.compilers.denoiser_plan
offers nearest_view for a 2x nearest output only when every read is the
first operand of a stride-one 3x3 projection. The plugin can sample the
original CHW input inside unfold or implicit convolution. Residual reads,
other kernels, unused outputs and unsupported readers are excluded.
Plan generation fails when this flag is requested without any match.

The planner checks channel joins and nearest upsampling in one topological
pass. It tracks only possible views and whether they have a reader.
An incompatible use permanently disqualifies that candidate, even when a
later operator could read it. Each requested view kind must have a match.
On the DDPM CIFAR-10 graph the joint pass preserves all twelve channel
joins and three upsampling choices in the original plan order.

Use a clean deployment for the first pass. Combine --nearest-views with
--channel-views and observed --minimum-bytes choices as needed. Import
the resulting plan, record a new phase trace, then run --scratch on the
new deployment alone. Dropping a physical output changes slot numbering
and keeps its input alive until the convolution. Compare matched warm
requests on the target device before selecting this candidate. Removing
an intermediate does not guarantee lower latency or lower peak memory.

## Fixed-width denoising plan selection

Run the MuxRT denoise_batch replay with --compare-plans, passing the
control first and the candidate second. Generate a denoise_batch_latents
report for those deployments, including a serial control and a batched
run. Use one source build of the diagnostic worker for both plans.
The diagnostic build records intermediate FP32 values. MuxRT checks
the resulting images again with each original deployment.

```sh
python -m axonmill.compilers.select_denoiser pair.json states.json --max-session-mib 124 > policy.json
```

The two reports must agree on host, hardware and weights. Both physical
plans must have state evidence at the measured width for the same
deployed worker and probe. The selector requires complete state hashes
for mixed step counts. It trusts the replay tool to compare raw outputs.
Digests detect mismatched artifacts and do not authenticate reports.

As in denoiser width selection, the candidate must win more than half
the pairs on each workload and reach at least 1.03 times the control
speed on median times for every workload. At least two distinct
workloads are needed. Each plan is charged its own session reservation
times the fixed admission limit. If the candidate fails, keep the
control if it fits. Otherwise fail without a policy. The denoiser-plan-v1
result identifies the selected physical graph, worker and weights for
local validation by builders.graph.batch. Width selection stays separate.

## Single-session decoder plan selection

Use MuxRT graph_layouts --compare-plans with the same control and candidate
at two or more prompt lengths per panel. Supply at least two panels with
disjoint lengths. Include all additional validation panels for the target
workload. The decision is limited to those lengths, prompts and hardware.

```sh
python -m axonmill.compilers.select_decoder screen.json holdout.json extra.json --max-session-mib 4 > policy.json
```

The replay producer compares full-vocabulary logits on a short prefix of
the measured input and the top eight scores at each generated position on production
shapes. Use trusted reports. The selector checks the diagnostic structure,
plan identities, paired order and token counts. It recomputes ratios from
24 alternating pairs per length. A candidate must reduce median first-ID
time and median time for the next 16 IDs, with a strict majority of wins
for each measurement at every length. Both timings include SDK overhead.
A faster decode cannot compensate for slower prompt processing.
An over-budget candidate or missed performance condition retains the control
when affordable. Otherwise selection fails. The graph-plan-v1 policy records
the selected physical digest and candidate results at each length. Pass it
to builders.graph.batch for local deployment validation.

### Confirm a deployment in both orders

Run each panel twice with the deployment arguments swapped. Keep the same
worker, SDK, host, device, weights and logical graph. Choose disjoint
lengths and disjoint prompt ID ranges for screening and validation. Each
report must contain the actual diagnostic prompt IDs. Regenerate older
reports that used a fixed diagnostic prompt.

```sh
python -S -m axonmill.compilers.compare_workers screen-ab.json screen-ba.json \
  --plan-holdout holdout-ab.json holdout-ba.json --max-session-mib 25 > policy.json
```

The first deployment in each AB replay is the control. Both directions
must agree on output IDs, full diagnostic logits and top-eight score
digests. For each length and phase, recompute the ordinary paired gate
and also sum times within each group of two successive pairs. Each plan
runs once in each slot per group. Require a lower median group total and
a strict majority of the 12 groups in each direction. A failed measurement
selects the control if it fits. Invalid or mismatched reports fail before
selection. The emitted `graph-plan-v1` includes both audits, the local
session budget and any failed measurements. MuxRT checks the selected
deployment locally. This comparison does not establish performance on a
different device or against an external engine.

## Exact-length decoder routing

Use --route-lengths with two or more decoder panels for the **same**
lengths. Vary --token-start on the MuxRT side so the ranges of synthetic
prompt IDs do not overlap. Keep the plans, SDK, worker, weights and
device fixed. The selector intersects the lengths that independently
pass both timing gates in every panel. It never interpolates.

For each phase, require a median speed ratio above one and a strict
majority of paired wins across all 24 pairs and independently in each
12-pair launch order. The `decoder-screen-v1` record keeps the minimum
ratio and minimum wins across panels for each group. These minima may
come from different panels. The record binds both physical plan IDs,
prefill and decode node counts, device, host and admission width. Its
`rejected` entries identify failed phase/order checks. Keep the original
panels for audit. This summary cannot authenticate the measurements.
A fallback decision includes both the proposed route reservation in
`route_session_mib` and the retained plan's `total_session_mib`. These
figures cover session reservations only.

For a device-wide ceiling, pass `--max-device-mib N` with
`--route-lengths`. Current MuxRT comparison panels also carry
`device_reservation` with identical per-worker `resident_mib` and
per-lane `work_mib` across the two profiles. The selector charges
one resident allocation plus work for every lane per worker, then
adds the session total. A shared worker counts once. Two independent
workers count twice even when they read the same weights file.
This is a conservative reservation. Measure peak usage separately.

Without an explicit device ceiling the policy sets `max_device_mib`
to the calculated `total_device_mib`. MuxRT recomputes the charge and
can enforce a lower local ceiling. With `--fallback-control`, a rejected
combination records `route_device_mib` and charges only the control in
`total_device_mib`. If the control also exceeds the limit, selection fails.
Old panels without the grant can be replayed offline without the flag.
Remeasure before packaging a new route.

For a long context with a small vocabulary, set `--token-period P` on
both MuxRT graph_layouts panels. Prompt position i uses token_start
plus i modulo P. Keep P and capacity fixed. Use disjoint half-open
intervals [token_start, token_start + P) across panels. The selector
checks token IDs against vocabulary width and prompt length plus
16 decode positions against capacity. Reversed comparisons also
require matching periods. Without a period the existing contiguous
range checks apply.

The graph_score_window fixture in MuxRT can retain packages with
`--keep-packages`. A ring control and compact-score candidate can
share a worker while keeping state ownership fixed. On the 64-token
fixture with P=32, starts 0 and 32, and lengths 32, 511 and 1009,
only 1009 cleared both pooled SDK phases on the local RTX 5060 Ti.
It fails the control-first prefill check under the current rule. Two
mixed replays failed to confirm a consistent gain, so the final
decision retained the ring control. Use fresh evidence per device.

```sh
python -m axonmill.compilers.select_decoder panel0.json panel257.json \
  --route-lengths --max-session-mib 5 > routes.json
```

A decoder-lengths-v1 policy names the control first, followed by the
candidate. Only listed initial prompt lengths use the candidate.
If the intersection is empty or the session budget cannot cover both
profiles, the tool fails without producing a policy. Keep the original
control deployment. The budget excludes resident workers and temporary
workspaces. Use the paired profile package only when the host has room
for both. Synthetic prompt results should be rechecked on application
traffic before enabling this in a service.

### Single-worker decoder routing

Add `--shared-worker` to `--route-lengths` for a runtime that admits one
session across both graphs. The resulting `decoder-shared-lengths-v1`
policy reserves the larger session size. Independent profiles keep the
sum. Both use the same per-length speed and correctness gates. Regenerate
measurements when the worker changes. AxonMill neither loads GPU weights
nor decides whether physical layouts can share storage. MuxRT must inspect
both plans against the shared state and weight layout before packaging.

Check the intended traffic mix against a fixed control before promotion.
Reducing resident memory relative to two workers can still cost throughput
when a single cursor serializes requests.

### Qualify a shared route on mixed traffic

The shared policy is a proposal. Run MuxRT's
`replays.benchmarks.graph_route_trials` with the control, candidate and
packaged shared worker. Pass the resulting JSON to the same
`select_decoder` command with `--qualify trials.json`. The original
phase measurements are rechecked before matching the proposal to the
replay. Use trusted local reports.

Each mix must exercise every selected length and at least one fallback.
Supply at least two distinct length distributions. Each burst generates
17 tokens per request. Use at least ten balanced alternating pairs per
mix. Selection requires lower median elapsed time and a strict majority
of paired wins on every mix. A tie or regression selects the original
control. Inconsistent outputs, routing, policy or measurements fail
validation. The returned `graph-plan-v1` selects one single-session
package through MuxRT's existing batch selector. This test does not
certify peak memory, external baseline gains or task accuracy.

### Multi-session shared graphs

For two decoder packages with the same batch width from 2 through 8,
`--route-lengths --shared-worker` produces `decoder-shared-batch-v1`.
The phase panels must be collected again at that width. The reservation
is the larger per-session amount multiplied by the admission limit.
Every admitted request can select the same graph. Mixed widths and
independent multi-worker routes are rejected.

Run the mixed replay at the same width. Include grouped and interleaved
orders as well as distinct distributions. Each trial must match the
serial control. The trace records the largest number of requests in
one projection per graph, with zero indicating no grouped projection.
Both graphs must demonstrate grouping somewhere in the replay before
promotion. The performance test still applies separately to every
trial. The `graph-routed-plan-v1` decision preserves the measured width
even when selecting the control package.

### Preserve the opening batch

Use `--unanimous` with `--route-lengths --shared-worker` on multi-session
decoder panels to propose `decoder-unanimous-v1`. Supply the same flags
with `--qualify`. A worker may open the candidate only if every prompt
in that opening batch has a screened length. A single fallback length
keeps the batch on the control graph. Existing sessions retain their
original graph.

The replay records `opening_batches` as lists of zero-based prompt
indices from actual dispatches. The selector checks that the lists
partition the workload, respect admission width and agree with every
traced profile. A trace covers the diagnostic run only. Timed bursts
are checked against the serial output digest. Always include a mix
with candidate-only batches and another with interleaved lengths.
The original throughput and coverage gates still apply to the proposal.

## Offline BF16 parameter audit

The checkpoint verifier reads each serialized parameter in blocks of at most
4 MiB and compares each block with a byte view of the source tensor. This
keeps bitwise checks, including signed zeros, independent of runtime loading.
The limit applies to the comparison buffer only. Mapped tensors, framework
allocations and the rest of the process have separate memory costs.

On Linux with Python 3.12, two fresh processes per model ran verify before
and after the change from 6cea495. Tracing started after importing Torch and
SafeTensors. The SmolLM2-135M-Instruct Torch export (272 parameters) went
from 109.0 to 5.0 MiB peak traced allocation. The Qwen3-0.6B ONNX package
(311 parameters) went from 594.4 to 4.9 MiB. Both complete reports matched.
Peak process RSS remained roughly 735 MiB and 1.87 GiB respectively.
Repeating the SmolLM2 audit on both formats with single and split files
also preserved all four reports.

Run `python -m evidence.checkpoint_memory SOURCE PACKAGE` from the project
root for each case in a fresh Linux process. PACKAGE contains mapping.json
and the package directory. The [baseline](../evidence/checkpoint-memory/before.jsonl)
and [bounded comparison](../evidence/checkpoint-memory/after.jsonl) record
both measurements and the audit report. Compare the report fields first.

## Terminal row demand

For greedy append with a multi-row prefill block, the final vocabulary
projection only needs the block's last row. Starting from that projection,
the planner walks backwards through consecutive residual additions and RMS
normalizations. It emits their IDs in execution order as optional
`last_rows` alongside `last_logits`. Each selected node feeds its successor.
The walk stops at a disconnection, a history write, an addition involving a
constant, or any other operation. In topological order all consumers of the
selected suffix are therefore inside the suffix or its final projection.

The consumer must acknowledge the suffix. Ordinary execution selects each
input's own final row, including when the other input is already one row.
Full diagnostic execution still produces every row. Existing plans with only
`last_logits` keep their projection-only behavior. Forced replay and
`--all-logits` omit both fields.

### Optional terminal projections

Use `--greedy --terminal-projections` to evaluate a wider suffix. The
backward walk keeps the union of demanded operands, so both projections
of a gated feed-forward branch can feed a later join. Additional eligible
operators are linear, SiLU, ReLU and multiplication of two dynamic rows.
A history boundary, constant elementwise input, disconnected node or
unsupported operator stops the walk. The proof refers to logical IDs even
when the native worker later combines projections or removes a private SiLU.

Row-count changes can switch CUDA kernels. Compare the same base and
worker with and without this flag, preserving a separate default plan.
Use measured first-token and next-16 timings and compare top-eight scores
with production row counts. Full diagnostics expand the suffix and cannot
validate production arithmetic on their own. A smaller row count alone
does not qualify a candidate for deployment.

### Final causal query

When the base mapping advertises `terminal_query` and the automatic
projection walk reaches a causal attention result, AxonMill can extend
the suffix by one query. The result must have only final-row demand, with
no history of its own. Both key and value inputs must remain history
writers. With this capability alone the walk stops here, leaving the
query and KV producers at full prompt width. MuxRT independently checks the suffix and uses each
request's last appended position, including for mixed-length batches.

Automatic tuning keeps the ordinary candidates and compares
`terminal_query`, its contiguous variant and its replay variant where
eligible. Older mappings omit this capability and keep the previous
search. Selection still checks output IDs, top scores, memory and both
timed phases. This changes prefill work only. Every decode turn was
already a single query.

### Multiple final queries

If the base also advertises `terminal_query_dag: true`, automatic tuning
offers a longer suffix when one exists. From each demanded causal result
the planner propagates final-row demand only to Q. The existing row-local
walk can then reach a preceding projection, independent branch or another
causal reader. All K/V producers stay in the history set at full width.
History writers, unproven operations, constant bias additions and unrelated
nodes stop the walk. The planner recomputes projection pairs and residual
fusions against the new boundary.

`terminal_query_dag` and its eligible contiguous and replay variants
use the existing `last_rows` format. The control and single-query plans
stay in competition. The execution path is selected by measured plans,
with the same output and timing gates as other automatic candidates.
Reduced query counts alone are insufficient for promotion.

## Batched paged attention activity

For a multi-session incremental greedy deployment, collect activity and
binding traces in the same invocation. Build the collector as in CUDA kernel
timing above. Use a fresh output path because the collector appends. Each
request in the input JSONL file needs a distinct ID and trace enabled.

```sh
MUXRT_POLICY=round-robin MUXRT_MEASURE_WORKER_STEPS=bindings \
  CUDA_INJECTION64_PATH="$TMPDIR/activity.so" AXONMILL_ACTIVITY="$TMPDIR/events" \
  "$HOST" run "$PACKAGE/deploy.json" < "$REQUESTS" > "$TMPDIR/replies"
python -m axonmill.compilers.batch_attention "$PACKAGE" "$TMPDIR/replies" "$TMPDIR/events"
```

The audit checks page counts and the expected split into complete eight-query
tiles and remaining queries. Each participating request contributes one
share of a launch. Counts must divide evenly for each phase, node, query
group and reported group size. CUPTI independently confirms aggregate
counts by kernel family and query group, plus the number of sampling steps.
The phase split comes from the binding traces. Compare the output digest
with the corresponding uninstrumented burst. Raw replies contain local
deployment and device identifiers, so publish only the aggregate.

### Binding activity to a measured decoder plan

For single-stream BF16 append plans, run graph_profile.py with
`--verify-projections` separately on each local deployment. Use the same
prompt length and decode count for both probes. The profiler checks the
local deploy entry, recomputes the graph and streamed weight digests,
and checks the file identities before and after measurement. It refuses
routed packages and multi-session admission. Use the routing or batch
harness for those workloads.

The profiler's `graph_sha256` covers the graph including the prefix proof.
Its `plan_sha256` covers the manifest excluding batch admission, matching
the corresponding entry of the SDK's `plans_sha256`. The two digests have
different meanings. Recollect legacy profiles before comparing calibration
runs or binding profiles to an SDK result.

```sh
python3 -m axonmill.compilers.compare_workers forward.json reverse.json \
  --activity control-profile.json candidate-profile.json
```

For a worker comparison, reverse the workers on one fixed plan. Run both
profiles with --verify-projections and a prompt length present in the SDK
panel. The reader checks matching projection sites and launch counts,
reconciles per-symbol kernel times with CUPTI and partitions the phase
span into projection time, other kernels, gaps between steps and gaps
within steps. Gaps alone cannot identify which host operation caused them.
The worker comparison uses graph_sha256 for the normalized plan identity.
The separate calibration check still requires an unchanged worker.

For a plan comparison, reverse the two plans. Activity stays in the first
panel's control and candidate order. AxonMill checks the host, worker,
weights, hardware and plan identities across tools. It checks workloads
and generated IDs between activity probes. Probe prompts are independent
of SDK timing prompts. GPU measurements are reported separately and do
not count toward the SDK speedup or paired wins.

## SD 1.5 decoder capture

The offline project captures the tensor graph and checks the spatial attention
adapter. The engine binds the artifact to checkpoint weights, assigns workspace
and chooses when to yield. Both projects can be tested independently. The shared
[spatial adapter](../axonmill/compilers/spatial.py) keeps the original DDPM and VAE
projection names. This milestone establishes a baseline for later rewrites.
A candidate must preserve accuracy and improve end-to-end performance against
a matching SGLang Diffusion configuration before a speed claim.

With local Diffusers SD 1.5 FP16 safetensors, PyTorch, ONNX and a CUDA device,
run from the AxonMill root.

```sh
python3 -m axonmill.compilers.export_vae "$SD15" "$EXPORTS"
python3 -m unittest discover -s tests -p 'test_*onnx*.py'
```

Keep vae.onnx with its external .data file. The alternative vae.pt2 uses only
ATen calls and loads in stock PyTorch. Both represent the same capture from a scaled
1×4×64×64 latent through post-quantization convolution to 1×3×512×512 RGB
before clipping. The exporter checks the reloaded Torch program against the
original Diffusers decoder with seed 193. The FP16 pointwise projection
adapter measured mean absolute error 0.0001793 and maximum 0.008301 on this
input, with a maximum allowed error of 0.01. The small ONNX spatial unit
test uses ReferenceEvaluator. For a full-size independent check, run
`python -m axonmill.compilers.check_standard_onnx "$EXPORTS" --vae`.
ONNX Runtime 1.32 on CPU compared with the Torch export on CUDA gave
mean absolute error 0.0001761 and maximum 0.0078125 at seed 193.
MuxRT imported both formats into the same VAE block sequence. The encoder, denoising loop and text processing are outside this export.

## Bounded external ONNX writes

The shared ONNX writer now slices parameters in logical row-major order
before making contiguous host copies. Each external write covers at most
4 MiB. Large rows are split recursively. Inline protobuf output still
materializes the tensor. The limit applies to the payload of a write, not
to total process memory or the source program.

For a CPU matrix stored as a dense transpose, each column slice is
packed before transposition. The external writer releases the previous
chunk before advancing. Split-half rotary export checks both numerical
equality and raw bits so reconstruction cannot change signed zeros.

A two-thread CPU replay of a transposed 8192 by 8192 BF16 linear weight
used the same loaded program and four alternating pairs of external saves.
Compared with 3555f5b the median save time fell from 336 to 132 ms.
The ONNX and sidecar files were byte-identical. These [samples](../evidence/transpose-export.json)
include writing and checking the model on tmpfs, excluding capture and
inference. This case specifically exercises column-major storage.

Run `python3 -m unittest discover -s tests -p 'test_*onnx*.py'`. The chunk
test includes transposed, sliced, broadcast and one-element tail views in
BF16, FP16 and FP32. A CUDA spot check used a transposed 1031 × 2051 matrix
of each dtype and compared SHA-256 with contiguous CPU bytes. Both the
standard ONNX files and their external weights for DDPM and SD 1.5 VAE
matched c4fea85 byte for byte. For the importer measurements, export DDPM
with `--external-data` and VAE into the same directory, then use the MuxRT
spatial_import replay. These checks measure offline build costs only.

## Installed route handoff and replay veto

MuxRT now consumes route proposals and deployment decisions through its
installed graph builder. The optimizer needs only measurement reports.
Generate the proposal using the same host binary that will package and
select the deployment.

```sh
python3 -S -m axonmill.compilers.select_decoder panel0.json panel257.json \
  --route-lengths --shared-worker --unanimous --max-session-mib 16 \
  --fallback-control > proposal.json
```

Check the schema. A decoder route goes to `axonmill-graph --muxrt "$HOST" --route`.
A graph plan with selected control goes straight to `axonmill-graph --muxrt "$HOST"
--select`. The optional fallback applies only when no length improves both
phases repeatedly or the route exceeds the budget while control still fits.
Overlapping prompt ranges, incomplete evidence and identity mismatches fail.

After packaging a route, replay mixed traffic in fresh processes. Keep the
same screening files, flags and budget. Supply each trial report separately.

```sh
python3 -S -m axonmill.compilers.select_decoder panel0.json panel257.json \
  --route-lengths --shared-worker --unanimous --max-session-mib 16 \
  --qualify first.json --qualify repeat.json > decision.json
```

Each replay must exercise the candidate in verification traces for at least
two distinct prompt distributions. All distributions, including those that
fall back entirely, must improve the median and win a majority of pairs.
The verified request count describes the trace taken before timing.
Repeated identical trials, different packages and inconsistent generated
IDs for the same ordered prompts are errors. A valid losing round vetoes
the route. The decision retains each round's metrics. This comparison ranks
two plans of one engine and does not establish gains over another engine.

## Mixed projection coverage

A shared decoder can submit rows from two plans in one projection. The
verification trace records homogeneous launches in projection_peaks and
cross-plan launches in mixed_projections. Each mixed record gives the
phase, number of control requests, number of candidate requests and launch
count for that composition. Entries must have unique phase and width pairs,
positive integral counts, enough verified requests of each profile and a
combined width within admission. Legacy traces remain usable.

The selector recognizes joint launches as evidence that both profiles
participated in batching. It reports verified_mixed_launches separately
from the timed bursts. Shared execution alone cannot qualify a route. The
same output, coverage, memory and paired latency gates still apply. Rebuild
the screening reports whenever the native worker changes.

## Optional shared attention

Use `--shared-attention` with `--route-lengths --shared-worker` on matched
multi-session panels to propose decoder-attention-v1. The default policy
keeps each profile's attention launches separate. The option is mutually
exclusive with `--unanimous`. A proposal needs a matching graph worker and
a new mixed-burst replay before it can be qualified.

Run the same command with `--qualify trials.json` for the decision. Each
round must show joint attention launches for at least two distinct prompt
distributions. Tile and tail counts are separate because one request may
use both grids. A tile record is only valid during prefill. The width of
each recorded grid must fit the measured admission width and the number
of available requests in each profile. These counts supplement the existing
projection, output, timing and memory checks. They cannot substitute for
projection coverage. A trace with joint attention under a different route
schema is rejected.

### Shared matrix projections

The standard ONNX writer accepts rank-two mm and matmul, matrix transpose,
ReLU and last-axis softmax. It preserves both immutable and activation
transposes as standard ONNX operations. Exporting a table shared by Gather
and a transposed output projection writes one initializer.

MuxRT can import the constant right-hand transpose as a linear projection.
The existing prefix analysis then handles terminal logits. A transpose of
live keys still goes through the keys rule and retains the producer's
history. Rebuild the proposal from the imported package when normalization
changes the graph digest. Never transfer node numbers from the source file.

### Warm service comparisons

Use the same two original scalar decoders and prompt length as the resident
experiment. MuxRT runs one host per panel. Both placements use the same
worker executable. One accepts two named models, the other accepts two
tasks on the grouped model. Supply both independent ABBA captures for a
repeatability check.

```sh
python -S -m axonmill.compilers.service_pair plain.json.gz reduced.json.gz live.json.gz --first first.json.gz
```

The old trials provide isolated IDs for every measured response. Their
timings are excluded. The two server captures must match on hardware,
host, resolved manifests, binaries, weights, task order, reservations and
workload. If the first predates normalized graph hashes, the second can
supply them only under this exact match. The summary records that join.

A memory saving requires the larger grouped process reading to beat the
smaller summed separate reading in every adjacent comparison. Both
snapshots are warm, outside the timing window. The speed flag requires
better throughput, pair median and nearest-rank p95 in every direction
with no increase in either task's median request, first dispatch or
remaining dispatch time. Neither flag authorizes a runtime policy.

### Decoder worker recovery

The MuxRT recovery replay interrupts its own grouped worker after both
sessions have acknowledged work. Use the original scalar references
and the exact grouped package that produced the record.

```sh
python -S -m axonmill.compilers.check_recovery plain.json.gz reduced.json.gz GROUP record.json
```

The package check is shared with the normal service replay. The recovery
audit requires two failed sessions, rejected early retries, an empty
process group GPU snapshot, a new worker, and interleaved requests matching
both reference sequences before and after the fault. The same host must
continue advancing dispatch turns. Only fresh requests are verified.
Recovery duration includes the observation calls, backoff, reload and
both new responses. Exclude this interval from speed comparisons.

## Paired branches from one activation

Run `python -S -m axonmill.compilers.prefix BASE PLAN --greedy --parallel-linear`
for an optional joint projection candidate. Use a fresh PLAN path. Compare it
with the same command without the final flag. Both Torch export and ONNX
use the same normalized graph and capability snapshot.

With a matching MuxRT builder both dual-output rewrites can participate
in the fixed-concurrency width search. For example, add
`--parallel-linear --fuse-residual-rms --max-sessions 4 --max-session-mib 1024 --measure-widths 2 4`
to a paired decoder build. Compare against the same widths without those two
rewrites before choosing a deployment. The width selector compares widths
within one plan. Each request owns its residuals and both projection outputs.

The `parallel_linear` map points from the earlier linear to the later linear.
The branches must have the same activation, private results consumed by RMS
or rotary, and compatible packed weights. State, replay and terminal suffix
outputs are excluded. The original weight bytes stay separate. After import,
verify that both phases expose the first node as a joint operation and omit
the second. No optimizer process participates in inference.

MuxRT may issue two launches for a single operation. The profiler checks
the widths and launch order of both planes against CUPTI. When both
weights use the eight-output layout, a joint launch requires compatible
grids and equal reduction depths on the actual device. For multi-row prompts both branches must also qualify for
eight-row tiles. At 96 rows the joint kernel moves from one warp per block
to two. Larger grids that require a block projection stay separate.

A mixed launch keeps one standard packed weight and one eight-output
weight. Both widths must be multiples of 32. For input width K of at
least 768 divisible by 256, the smaller output has at most two 16-column
panels per SM and the larger has more than two and at most four. Either
plane may come first. With fewer than 96 rows and both grids eligible
for eight-row tiles, expect `mixed_projection<true>` for one row and
`mixed_projection<false>` otherwise. The template flag selects the
single-row path. Other shapes can still issue two launches.

Use the same plan on both workers with `compare_workers --activity OLD NEW`.
Collect both activity reports with the same profiler version and
`--verify-projections`. Each paired record includes `parallel_columns` in
graph order and `plane` (-1 for a joint launch, 0 and 1 for separate
launches). The comparison checks both branches, node identities, widths
and per-request execution counts before adding split costs. It retains
the physical launch counts for validation against the CUPTI trace.
Regenerate older parallel reports that lack plane metadata. Measure both
prompt and decode phases before selecting the candidate.

### Identical artifacts from two graph frontends

Use the MuxRT graph_quality --frontends panel with independently imported
ONNX and Torch deployments. This supports an external optimizer without
assuming any particular fusion, candidate name or prefill width. Both
deployments must match the same audited checkpoint, configuration, native
manifest, graph, worker and weights. Supply distinct export and source
mapping digests. Rebuild from the named exports to check provenance.

Run the same qualify_decoder command as for a fusion comparison. Reports
tagged frontends-v1 select the decoder-frontends-v1 gate. This requires
identical native answers and retains every correct reference answer,
including when another newly correct answer offsets a loss. The same
two-order speed and sampled peak limits apply. The timing panel may be
shared only for identical deployments. Historical fusion comparisons keep
their original policy. Neither policy certifies accuracy on other tasks.

## Diagnosing autoregressive drift

Run this after collecting both dual-frontend comparisons for the same
deployment. The first five arguments accept JSON or gzip. Omit the
optional replay arguments to run without Torch, weights or a GPU.

```sh
python3 -m axonmill.compilers.decoder_drift labels.json.gz \
  vllm-answers.json.gz vllm-perf.json.gz \
  sglang-answers.json.gz sglang-perf.json.gz \
  --replay /path/to/local/checkpoint prefix.json
```

The tool validates the paired reports, rejects frontend disagreement and
retains the original qualification verdict. It records every disputed
question and the first differing token per three-way trajectory. Step zero
is prefill. The optional CUDA control checks the panel and checkpoint
digests, then feeds the shared history to Transformers eager attention.
For decode it also feeds the same tokens one by one with a fresh KV cache.
FP32 uses upcast BF16 weights. All control scores come from Transformers,
including scores indexed by the engines' selected token IDs. These are
diagnostics on a selected subset and cannot replace the full quality gate.

Add `--full-panel` to the replay command to include every question, even
when all three engines returned the same token. For each precision,
`full_panel` stores the control's unrestricted greedy token IDs in panel
order. Each engine entry counts different IDs, including differences
between two wrong answers. Zero-based `missed_by_engine` lists questions
the control alone got right relative to that engine. `missed_by_control`
lists the reverse. Both lists compare the same questions and preserve
the original reference verdict. FP32 replay is diagnostic only.

## Decoder admission and execution width

A streaming client can keep a session open between turns. For incremental
greedy decoders, set the maximum number of resident sessions separately
from the number of requests scheduled together on one step.

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --graph decoder.onnx --output deployed \
  --batch-size 2 --max-sessions 4 --feedback --max-session-mib 512
```

Both flags also work with prefix.py in deployment mode. Width defaults to
one and ranges up to eight. Capacity defaults to width and can increase to
64 with a matching MuxRT importer. Candidate ranking and final verification
charge the rounded per-session reservation times capacity. The budget here
covers session storage only. Admission also depends on runtime headroom.

Strategy requests carry the explicit capacity in max_sessions. When it is
omitted, external v1 providers receive the original request shape. Use
batch_size for per-step decisions. Candidate session_mib is already the
total across all reserved slots.

## Selecting step width with fixed capacity

Use MuxRT's installed graph builder to compare several packages made
with the same session capacity, graph, worker and weights. Place width
one first and keep the scheduler setting unchanged through deployment.

```sh
"$(dirname "$HOST")/axonmill-graph" --muxrt "$HOST" --measure-widths serial pair quad --fixed-sessions 4 > widths.json
"$OPTIMIZER" select-decoder-width-v1 widths.json --max-session-mib 24 > policy.json
"$(dirname "$HOST")/axonmill-graph" --muxrt "$HOST" --select policy.json serial pair quad --max-session-mib 24
```

AxonMill scores the worst median burst speedup across workloads and
requires a paired majority of wins on each workload to replace width
one. Every candidate pays for all four session slots. The optional
`--require-shared prefill.linear decode.linear` filter requires every
node of each named kind to reach the proposed width on every workload.
Serial execution remains the fallback within budget.

The graph-batch-fixed-v1 policy carries both limits, the scheduler and
the CUDA device digest. Re-measure after changing any of these, the
host, graph, worker or weights. Legacy graph-batch-v1 reports assume
one admitted session per batch lane. Neither policy establishes
first-token or decode parity with another inference engine.

## Check multiple checkpoints

Run the standalone optimizer against two or more independent pairs of
Torch and ONNX imports. Each directory contains the four raw reports
`vllm-answers.json.gz`, `vllm-perf.json.gz`, `sglang-answers.json.gz` and
`sglang-perf.json.gz`. Use the corresponding frozen labels for each tokenizer.

```sh
"$OPTIMIZER" check-decoder-suite-v1 \
  --workload a "$LABELS_A" "$REPORTS_A" \
  --workload b "$LABELS_B" "$REPORTS_B"
```

For measured deployments add `--require-selection`. Each report directory
must then include `build.json`, `run-0.json.gz` and `run-1.json.gz`.
The verifier independently replays the plan choice for every workload,
checks the original label bytes, sources, hardware and deployment identity
against the external captures, and reports the selected plan and build digest.
Keep the original labels file intact, including its compression. The default
mode also accepts historical external-only captures.

Each workload includes a `divergence` record for offline replay. The
selector first verifies that the native histories, questions and deployment
are the same across reference runs. It compares each reference separately
against the native output. A difference with one reference cannot truncate
the comparison with the other. Each generation record contains the measured
case, prompt length, zero-based step, shared generated prefix, first differing
IDs and consumed input count before sampling. Step zero is prefill. The
choice records preserve both frontend IDs, the reference ID, the expected
ID and which frontends lost a reference-correct answer. Attach the plan
digest, prompt digest and seed to replay these boundaries in MuxRT.
Historical reports without a plan digest can be inspected but cannot
authorize a deployment replay. Diagnostics do not change promotion criteria.

To decide whether further plan search is promising, add `--plan-coverage`.
This includes selection replay. It requires 16 generated IDs at lengths
16, 128 and 512 in both internal reports. For each length and phase,
`required` is the largest ratio of selected latency to peer latency
across both engines, each order and pooled measurements. Values above
one indicate a shortfall. Internal ratios divide selected latency by
candidate latency using paired medians for the same import, panel and
order. `consistent_gain` takes each eligible plan's lowest ratio and
reports the highest of these minima. `fastest_observed_gain` includes
even disqualified trials and individual favorable measurements for
diagnosis. `consistent_candidates` lists eligible plans that clear all
estimated timing targets together. Internal and external prompts differ.
Always run full external checks before promoting a different plan.
These estimates do not affect selection, release status or exit code.

Each workload must use its own checkpoint and graph. Keep the device,
runtime binaries, stream configuration, context capacity, reference versions
and labeled question set fixed. Token IDs can differ between workloads.
Within a workload both comparisons must agree on the native outputs and
the deployment. Collect reports on trusted machines and review the input
panels before interpreting accuracy.

The command recomputes each dual-reference result from raw samples. The
intersection of failures per peer helps prioritize engine changes. Any
individual failure still returns exit code 1, even with an empty intersection.
Invalid evidence returns 2. This diagnostic command never publishes a package.

### Deliver all measured checkpoints together

Use the original measured deployments built with `--text`, the matching
installed runtime, and the report directories from the two-reference
runner. For each workload provide its name, original labels archive,
reports and ONNX deployment. The name becomes a directory under the new
output path. Use letters, digits, hyphens and underscores with an
alphanumeric first character.

```sh
"$OPTIMIZER" promote-decoder-suite-v1 --bundle-runtime "$HOST" \
  --workload first "$LABELS_A" "$REPORTS_A" "$PAIR_A/onnx" \
  --workload second "$LABELS_B" "$REPORTS_B" "$PAIR_B/onnx" \
  --output "$RELEASE"
```

This command always replays the internal selections. It evaluates all
workloads before opening any deployment. A quality or performance failure
returns 1 with a diagnostic report and leaves the destination absent.
If every workload passes, the optimizer checks the measured files and runs
native generation in each staged bundle. It moves the completed directory
into place only after all bundles succeed. The JSON report includes the
SHA-256 digest of each policy. Existing destinations are never reused.
Invalid evidence or a staging failure returns 2.

### Compare optional linear backends

Use an installed MuxRT graph builder compiled with cuBLAS 13 headers and
make the cuBLAS 13 shared library available to the worker. The default
decoder remains independent of that library.

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --checkpoint "$CHECKPOINT" \
  --capacity 640 --prefill-rows 512 --stream-turns 16 --max-session-mib 512 \
  --pair-projections --parallel-linear --fuse-residual-rms --audit-weights \
  --linear-provider cublas --measure-plans screen.json holdout.json --output "$PAIR"
```

Choose `cublas-prefill` or `cublas-decode` to change one phase, or
`cublas` to change both. For example, a plan can contain
`"linear_providers":{"w2":{"prefill":"cublas","decode":"native"}}`.
MuxRT uses the execution phase even for a one-token prompt. The two
phases share the same row-major weight buffer. The native phase can
therefore lose the benefit of its usual packed layout. Always measure
the full generation before adopting a phase-specific plan.

Use `--linear-provider cublas-prefill-packed` to keep a separate packed
decode layout on supported CUDA workers. AxonMill selects packable independent
weights with at least one reader outside the final-row suffix. A shared weight
gets one extra BF16 copy regardless of its reader count. The source package
keeps a single weight file. MuxRT charges the extra device allocation to the
resident reservation before admission. The session budget covers KV and
scratch separately. This mode needs cuBLAS 13 and spare GPU memory.
An explicit fixed build enables it directly. Measured selection still rejects
increased peak memory. Neither path changes release requirements.

Use `--linear-provider cublas-prefill-shared` for the same eligible weights
with one BF16 buffer sized to the largest selected matrix. Each prefill
projection restores rows on the same CUDA stream as its cuBLAS 13 call.
Decode uses the original packed weights. The extra work may increase
short-prompt latency. Measured selection still checks actual peak memory.

Add `--linear-min-rows 128` to that shared provider to keep small prefill
blocks on the packed native path. Each binding records the inclusive
threshold in `min_rows`. Choose an integer from 2 through the prefill
block limit. MuxRT checks each actual projection size, including the last
partial block. Omitting the option keeps the original behavior. A fixed
build uses this threshold directly. During plan comparison it applies only
to the shared provider alternatives. The native control remains unchanged.
Use measured timings on the deployment GPU to decide whether the tradeoff
justifies the shared allocation.

With `--measure-plans`, choosing a backend keeps the default graph
rewrites and both history layouts in the competition. Each static plan
gets its own backend alternatives. The optimizer recomputes eligible
weights after rewriting so fused branches retain their private layouts.
Explicit static proposers receive the same expansion. By default they
replace the built-in rewrite set. Add [`--include-default-plans`](strategies.md#compare-external-and-built-in-decoder-plans-together)
to measure both sets. Adaptive trials stay under search control.

The original plan stays in the comparison. The optimizer proposes cuBLAS
for independent linear operations throughout the graph, only in the final
row suffix, or outside that suffix. Each weight uses one binding across all readers. Fused branches keep their packed weights. Duplicate proposals are
removed by plan identity. A candidate must preserve the measured outputs
and pass both phase timings, reservation and peak memory checks.
Keep both panels representative of the actual deployment.

Without `--measure-plans` the flag explicitly builds the first alternative
without timing or parity checks. Use that mode only for controlled trials.
Changing FP32 reduction order can change greedy predictions. The provider
requires incremental greedy execution at batch width one. External plan
producers can supply a `linear_providers` map of weight IDs to `"cublas"`
to explore other partitions of the graph. An unavailable requested library
or an unbound weight fails deployment.

### Replay plan selection with both external comparisons

Use the evidence directory written by MuxRT's `graph_qualification` benchmark.
Run this offline with the frozen compressed labels for the same tokenizer.

```sh
"$OPTIMIZER" promote-decoder-v2 --details --labels "$LABELS" \
  --selection measured "$D" --candidate measured \
  "$D/vllm-answers.json.gz" "$D/vllm-perf.json.gz" \
  "$D/sglang-answers.json.gz" "$D/sglang-perf.json.gz"
```

With `--selection`, supply one directory per named candidate. The checker
recomputes the default internal choice from run-0.json.gz and run-1.json.gz
at the recorded session budget and a speedup floor of 1. It checks the
choice against build.json and binds the physical plan, device, host, worker,
weights, two frontend digests and mappings to the external reports before
allowing publication. The plan digest in the internal artifact is called
graph_sha256. It corresponds to plan_sha256 in the external records.

Exit 0 means a candidate qualified, 1 means valid evidence with no winner,
and 2 indicates invalid input. The example writes no deployment. Existing
external-only comparisons can still omit `--selection`. Keep trusted
measurement records. Recomputing decisions does not authenticate their origin.

### Deliver the qualified runtime without rebuilding

For a native text directory, include `--text` when preparing the paired
checkpoint for qualification. Append the following options to the
`promote-decoder-v2` command above, using the measured installation.

```sh
--deployment measured "$PAIR/onnx" --bundle-runtime "$HOST" --output "$RELEASE"
```

Supply one deployment for each named candidate. Only a passing candidate
reaches packaging. The optimizer stages the verified worker, weights,
manifest, tokenizer and execution policy with the native host, probe and
notices. It checks the staged host against the benchmark digest and runs
one token of native generation before moving the directory into place.
No export, plan search or compilation occurs here. The runtime inventory
also covers the selected policy and local text and deployment settings.
The probe and notices are copied from the supplied trusted installation.
Their inventory hashes describe the staged copies. Keep the qualification
reports and the printed policy digest separately for review.

The earlier `decoder-v1 --bundle-runtime` path still builds a local preview.
Only the promotion command recomputes the dual-reference release checks.

## Hardware calibration in decoder plan selection

Pass the JSON output of `graph_profile --calibrate-projections DIR --filter-regressions`
to `decoder-v1 --dispatch-profile FILE` alongside `--auto-tune` or `--measure-plans`.
Use the same GPU, driver, host, worker, weights, stream and graph settings for both runs.
AxonMill matches the inspected graph to its calibration and proposes a calibrated
plan when the independent GPU check passes. A failed gain check leaves the ordinary
plans in contention. Both import paths must agree and the full replay checks top
scores and latency. The selected plan and trial history are under `competition/`.

For single-session greedy CUDA execution, `linear_dispatch` version 1 records
the SM count and a map from a compact JSON array of layout, rows, input width,
output width and gating flag to a worker candidate index. MuxRT validates the
bindings at load time. The deployment needs no calibration cache. Rebuild the
plan after a hardware or worker change.

When a native graph matches, AxonMill can also propose its single-row
choices for other native plans with the same graph, weights, prefix proof
and projection fusions. Allowed differences cover contiguous versus paged
history, prefill blocks, terminal rows, residual normalization and scratch
placement. Unknown fields must match. Plans with their own dispatch are
left intact. A cuBLAS prefill plan must otherwise match the parent exactly
and preserve packed native decode. Both private and shared prefill buffers
are eligible. Multi-row choices stay on the original calibrated plan. The worker can use them on any native single-row launch, including
a final-row projection during prefill. The optimizer keeps the original
alternatives and asks MuxRT to inspect the new plans before comparing
both imports. The workspace must stay identical to the corresponding
uncalibrated plan. Timing, score agreement and peak memory still determine
eligibility. See `dispatch_profile.combined` in the trial report for the
source plan of each combined candidate.

### Propose decode schedules without a profiling library

Use `decoder-v1 --auto-tune --max-session-mib 128 --event-trials` with
a MuxRT graph worker that reports `dispatch_key` on restored timings.
This option is exclusive with `--calibrate-with` and `--dispatch-profile`.
It uses the same native parent selection and isolated timing cache as
the collector path below. A restarted worker must reproduce the baseline
token IDs. Only single-row choices with a measured median more than
5% faster than their default are proposed. Conflicting observations or
an incompatible timing protocol stop the build. With no eligible change,
the ordinary plans still compete.

Native event timing keeps eligible CUDA Graph plans in the competition.
For a focused comparison use `--reserve-session --event-trials --decode-first`
with the previous fast build protected by `--protect-graph`. The worker
disables capture for calibration and traced binding checks. Each proposed
schedule is fixed before replay and timed again end to end. Single-row
choices can cross capture and reservation boundaries when the same graph,
weights and projection layout are present. Prompt choices stay on the
measured parent. A change to the projection fusions or an unknown plan
field prevents transfer.

The `event_trials` entry in `competition/trials.json` records the parent,
observed medians and proposed choices. These observations cannot be
replayed as a qualified CUPTI profile. MuxRT checks the keys, device
and workspace. The optimizer compares full schedules on both imports
with output and top-score checks before selecting a deployment.
No timing cache is required by the installed worker.

### Calibrate during an automatic build

With a trusted CUDA 13 CUPTI collector built as in the kernel timing
section, add the following options to a dual-import decoder build.

```sh
--auto-tune --max-session-mib 128 --calibrate-with "$COLLECTOR" --decode-first
```

The optimizer asks MuxRT to inspect the eligible schedules. It profiles
one native plan with the fewest decode nodes, preferring a larger prefill
block and then contiguous history on ties. This heuristic limits profiling
cost. Every ordinary candidate remains in the timed comparison. The probe
uses a prompt bounded by the block size, vocabulary and remaining capacity
for 15 decode steps. The temporary deployment and timing cache are removed
before the full comparison. If kernel intervals overlap, the optimizer
discards the ambiguous recording and makes one fresh attempt. A second
overlap skips the calibrated alternatives. Other errors still stop the
build. The trial file records the parent, attempts and calibration result.
Use either live calibration or a saved dispatch profile.

The optional `--decode-first` ranking compares the worst continuation
speedup across prompt lengths, launch orders and both imports on the
screening panel. First-token speedup and smaller session reservations
break ties. Output agreement, memory checks, phase floors and independent
holdout confirmation still apply. Use the same flag on `select-graph-v1`
for offline replay. The promotion checker reads the recorded ranking
and reproduces the selection before checking the deployment identity.
External selectors and this built-in ranking are mutually exclusive.

## Screen a runtime change across checkpoints

Use the decoder optimizer with two or more independent checkpoints.
Run MuxRT's graph baseline with `--screen-worker` twice per checkpoint,
swapping candidate and control in the second report. Each report already
includes both launch orders. The input may be JSON or gzip-compressed JSON.

```sh
"$OPTIMIZER" screen-workers-v1 --pair a-forward.json a-reverse.json \
  --pair b-forward.json b-reverse.json > worker-screen.json
```

A valid comparison uses one GPU, host, SDK, capacity, CPU placement and
worker pair. Each checkpoint has its own fixed plan, weights and prompts.
The screen verifies token agreement within each pair. It reports the
pooled median speedup and the minimum order speedup for first-token
latency and the following 15 tokens at each length. Exit 0 means no
observed slowdown or peak memory increase. Exit 1 preserves the report
and flags regressions. Invalid comparisons exit 2. This strict diagnostic
can flag timing noise. It does not establish accuracy or external parity.

## Relate a worker comparison to control GPU activity

Pass `--control-profiles P16 P128 P512` to
`python3 -m axonmill.compilers.compare_stream_workers --reverse-second FORWARD REVERSE`.
Use graph_profile with `--decode-steps 15 --verify-projections --trace-copies`
for each prompt length on the first report's control deployment.
The optional output contains the usual comparisons plus per-length GPU
costs for the control. The tool checks host, worker, plan, graph, weights,
hardware label and deployed stream. The profiler uses sequential token IDs,
so these traces describe the same shapes with different inputs. They have
no physical device UUID. Collect on the same device as the worker comparison.

The gap-only speedup limit divides the measured phase span by summed kernel
time, assuming unchanged serialized kernels and zero gaps. It includes gaps
within and between steps. Copies can overlap work. Client handoff, admission
and other work outside the measured GPU span are excluded. Treat this as a
planning estimate. Release decisions still use the external end-to-end suite.

### Inspect prompt segmentation on a frozen panel

For a dual-reference capture, pass the MuxRT graph_choice_replay report to
`python3 -m axonmill.compilers.decoder_drift LABELS VLLM_ANSWERS VLLM_PERF SGLANG_ANSWERS SGLANG_PERF --split-trace TRACE`.
Keep the first answers file byte-identical to the input used during tracing.
This compares the ranked native scores with and without a final-token prompt
continuation. The replay worker can differ from the original capture and its
digest is reported separately. A zero rival gap means the correct token tied
the winner. A null gap means it was outside the recorded top eight.
The diagnostic leaves the original qualification decision unchanged.

## Capture fidelity on real prompts

The offline decoder export preserves the original FP32 square, mean,
epsilon, reciprocal square root and product before BF16 rounding and
scaling. A single fused normalization can change CUDA results even
when a CPU export probe matches exactly. The ONNX writer recognizes the
private expression on a graph copy. Use the matching MuxRT builder for
new PT2 files. Previously exported PT2 files remain supported.

Run the source diagnostic with the original trusted exports, an audited
checkpoint and the tokenized panel used for paired qualification.

```sh
python3 -Bm axonmill.compilers.decoder_drift "$LABELS" \
  "$VLLM_ANSWERS" "$VLLM_PERF" "$SGLANG_ANSWERS" "$SGLANG_PERF" \
  --full-panel --replay "$CHECKPOINT" "$PANEL" --exports "$EXPORTS"
```

The exports mode replaces the ordinary BF16/FP32 replay with three BF16
controls. The verified PT2 graph determines the checkpoint attention
implementation. The diagnostic recognizes the same logical attention
calls as the ONNX writer and rejects missing or mixed forms. It records
unrestricted greedy IDs for the unpadded checkpoint (stage `eager` or
`sdpa`), right-padded checkpoint and reloaded PT2. On the latter two it compares all vocabulary scores
at the last real token. It verifies the ONNX source and any external
weight file without executing an ONNX backend. To compare a new PT2
lowering against frozen engine records, use the new export directory
and add `--pair-receipt "$PAIR/pair.json"` from an independent paired
import. The ONNX digest, native manifest and weights must still match.
The diagnostic preserves the original qualification verdict. Repeat
native and external tests independently for any new release candidate.

Add `--forward-trace "$TRACE"` to the exports command for a native
full-shape control. Generate the trace with MuxRT's
`replays.benchmarks.graph_forward_scores` from the same export directory.
The diagnostic checks the original panel, last real positions, source
hashes, host and weight audit. The native worker may differ from the
qualified one. Its digest is recorded separately. Compare
`capture.stages.pt2.engines.native_forward.different` with
`native_forward.engines.muxrt.different` to distinguish a difference
already present on the full graph from one introduced by incremental
execution. These counts cover first-token winners only.

## Check source fidelity before tuning

Run this diagnostic offline with trusted exports and the matching frozen panel.
It loads the Torch program on CUDA and compares three BF16 accumulation
configurations with the paired native forward trace. Use the top-eight
digest and winning IDs to separate source differences from incremental
execution differences. The ONNX path is checked through the paired trace.
This diagnostic does not choose a deployment or certify performance.

```sh
python3 -Bm axonmill.compilers.capture_drift "$EXPORTS" "$PANEL" "$QUALITY" "$FORWARD_TRACE"
```

## Plan from logical graph data

Run `axonmill plan-ir-v1 IR plan.json --greedy --prefill-rows 512` with
the standalone optimizer. The fixed-shape BF16 input is a directory
containing graph.json and weights.bin. The JSON envelope contains schema
`bf16-graph-v1`, graph, sources, graph_sha256 and weights_sha256. The
logical graph contains version 1, dtype bf16, constants and nodes.
The graph digest covers Python's sorted, finite JSON serialization of
the graph alone. The weights digest covers the complete raw BF16 file.
A producer can use MuxRT's offline `--export-ir` adapter for ONNX or PT2.

No CUDA deployment, framework, worker, hardware capabilities or measured
policy is required here. The planner checks the digests while deriving
the incremental plan. Device-aware selection remains a separate stage.
Pass the same IR directory and plan to the MuxRT builder for final validation.

### Target-aware build inputs

For a matching installed MuxRT builder, fixed and measured decoder builds
use `--prepare-ir` to stage logical graph data and a graph-target-v1
capability report. AxonMill checks the report against the installed worker
and logical identities before proposing plans. A worker digest is required
even when the caller only inspects the report offline. Workspace and scratch
costs come from inspection of the physical candidate. A capacity or layout
offer alone cannot establish that cost. The adapter advertises the
protocol through libexec/muxrt-graph/target-ir-v1. Older builders retain
the unplanned deployment input path. A malformed advertised report fails
the build. It never triggers silent fallback.

The standalone plan-ir-v1 command remains independent of the target
report. Device-dependent proposals are inspected by MuxRT before use.

### Shared attention inputs

A head transpose may feed several causal SDPA calls, including queries
that depend on earlier attention results. The exporter retains the view
until its last reader has been folded. Every reader must satisfy the
same causal, scale, layout and dropout checks. A non-attention use of
the transpose still rejects the fold. Each result must have its own
transpose and query-shaped restore. The planner deduplicates history
by matrix producer identity. Sharing a key does not imply shared values.

### Distinguishing local and accumulated numerical drift

`node_error --details` includes all logical nodes under `comparisons`.
The propagated columns compare a complete Torch replay with the device
capture. The local columns (`differing`, `max_absolute_error`) re-evaluate
one node with the exact native inputs. A changed output with zero local
error can therefore be traced back through the producer edges.

For short prefixes, `--compare-eager` additionally evaluates causal SDPA
with explicit BF16 scores and probabilities on the captured operands.
This diagnostic materializes a quadratic attention matrix. It implies
`--details` and records `eager_bf16_differing`. It leaves the original
reference and token parity criterion intact. Agreement only identifies a
matching arithmetic path for the observed inputs.

### Repeated service quality screening

Run from the AxonMill root on a fixed model, tokenizer, peer build and policy.

    python -m axonmill.compilers.retention "$QUESTIONS" "$SOURCE" \
        --peer "$RUN1/quality.json" --peer "$RUN2/quality.json" \
        --order-errors "$RUN2/order-check.txt" --candidate trial "$NATIVE"

Use the prepared question bytes, reloaded source predictions, raw paired
quality files and native forward/reverse quality.sh reports. Repeat --candidate
for additional plans. Use --order-errors only for failed runs from this same
panel. Copy the probe's question lines into that file. They can block a
decision and add observed positives, never authorize a candidate.
A wrong choice on any question previously answered correctly by the
source or any peer run rejects the trial. Peer disagreement blocks all
trials even when scores tie. Exit 1 means no candidate survives. This is
a prefilter. Device identity, timing, deployment parity and memory still
require separate checks.
