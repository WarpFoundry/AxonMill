# Gated hybrid export

[Supported checkpoints](https://github.com/WarpFoundry/AxonMill#supported-checkpoints) · [Single checkpoint](#one-deployable-checkpoint) · [Separate graphs](#separate-exports) · [Runtime regression](#frozen-runtime-regression)

The optional frontend targets a tied-embedding BF16 text decoder with
alternating full attention and gated delta blocks. Its source adapter
currently reads the Qwen3.5 language layout. It preserves FP32 recurrence
parameters directly from SafeTensors. Use trusted local graphs only.

For native workers with optional weight layouts, see [measured deployment profiles](native-profiles.md).

## One deployable checkpoint

For an installed native MuxRT decoder runtime, run the following from the
AxonMill root on a trusted build machine. Choose a new output directory.

```sh
python3 -m axonmill.compilers.hybrid_bundle "$CHECKPOINT" verified --capacity 1024 > build.json
```

The command reloads both serialized exports and independently lowers their
operator graphs. It compares plans, tensor names, shapes, dtypes and bytes
before moving the ONNX external SafeTensors file into the final checkpoint.
Only the checkpoint directory and the redirected fingerprint report remain.
The temporary directory is a sibling of the output and needs space for
both graph formats. A failed comparison discards the staged files.

Copy the verified directory to the target and run
`bin/muxrt chat /path/to/verified "What is the capital of France?" 16`.
For paired benchmarking, create two independently lowered checkpoints in
one build. The destination must be new.

```sh
axonmill hybrid-bundle "$CHECKPOINT" verified-pair --capacity 1024 --paired > pair.json
```

Pass `verified-pair/pt2` and `verified-pair/onnx` to the MuxRT benchmark.
The two directories contain separate files. The build records the exported
graph hashes, reloads and lowers each graph, and compares the SHA-256 of
every output file before installing the pair. An error discards the
staging directory. The CLI reports both sets of hashes under `checkpoints`.

This path releases the temporary Torch archive before serializing its
checkpoint and moves the validated ONNX external weights into place.
Budget space for two weight sets plus graph and filesystem overhead.
The export files themselves are temporary. Use the separate commands
below when you need to keep the graphs for inspection.

## Prefill projection order

On a MuxRT gated-blocks worker that supports `prefill_tail`, use one
binary to evaluate multiple schedules. For example, to apply the matrix
schedule only within blocks containing gated attention, run

```sh
axonmill hybrid-bundle "$CHECKPOINT" trial --capacity 1024 --paired --prefill-tail gqa-matrix
```

Both `hybrid-bundle` and `hybrid-plan` accept these settings. The mixer
handles attention or recurrent state. FFN denotes the feed-forward network.

| Option | Delta mixer | Delta FFN | Attention mixer | Attention FFN |
|---|---|---|---|---|
| scalar | scalar | scalar | scalar | scalar |
| matrix | matrix | matrix | matrix | matrix |
| delta-matrix | matrix | matrix | scalar | scalar |
| gqa-matrix | scalar | scalar | matrix | matrix |
| ffn-matrix | scalar | matrix | scalar | matrix |
| mixer-matrix | matrix | scalar | matrix | scalar |

The last two options require a MuxRT worker with separate mixer and FFN
settings. Earlier workers reject these values at import.

For the ten other combinations, set the Delta and GQA block modes
separately. Each takes `scalar`, `matrix`, `ffn-matrix` or `mixer-matrix`.
This example uses matrix tails for Delta feed-forward projections and
GQA mixer projections only.

```sh
axonmill hybrid-bundle "$CHECKPOINT" trial --capacity 1024 --paired \
  --prefill-tail delta=ffn-matrix,gqa=mixer-matrix
```

Each of the 16 combinations has one name. Use the short names above
whenever they apply. This lets `hybrid-screen` group repeat captures of
the same schedule. Use the same name in `--policy` and `--prefill-tail`.

Each setting controls the reduction order for the incomplete final rows
of a multi-token prefill. It leaves the weights, precision, classifier
and single-token decode policy unchanged. Rounding can change the
predicted token. Evaluate the resulting checkpoint on the target GPU
before deploying it. The compiler records the requested policy without
selecting a winner or certifying accuracy.

Omit the option for the original checkpoint format and worker defaults.
Explicit policies add a `prefill_tail` field to every block. Older MuxRT
workers reject the extra field. Use the same policy for both exports
when comparing graph formats.

### Reproduce intermediate rounding

Pass `--graph-rounding` to `hybrid-bundle` or `hybrid-plan` to request the
exported BF16 boundaries at the delta sigmoid gate, the normalized
value before gated scaling, and the attention rotation. MuxRT evaluates
rotary frequencies with the same order of operations as the graph.
This also applies during decode, since keys and recurrent state can live
beyond the initial prompt. Projection tail selection remains independent.

The flag writes `"rounding": "graph"` into every block. Older workers
reject this field. Without the flag, the configuration and the native
worker's hardware-dependent rounding remain unchanged.

Use this setting for numerical comparison. Reductions, matrix products
and the recurrent scan can still differ from the offline implementation.
Verify answer retention and performance separately before deployment.

### Screen candidate policies before a full replay

Run `axonmill hybrid-screen` on the build machine with sequential MuxRT
benchmark captures. This command accepts plain JSON and gzip files and
uses only the standard library. It never loads the model. For example,

```sh
axonmill hybrid-screen questions.json samples.json \
    --peer peer.json --history earlier-peer.json \
    --policy scalar scalar.json --policy matrix matrix.json \
    --policy delta-matrix delta-pt2.json --policy delta-matrix delta-onnx.json \
    --policy gqa-matrix attention.json
```

Use one checkpoint and device per invocation. Verify the weights, worker,
policy names, GPU and launch settings before comparing. The captures
record the tokenizer and panel hashes but cannot establish these other
identities. Supply the scalar control and at least one historical peer.
Repeat `--history` for additional peer runs. Repeat `--policy` with the
same name to check both graph imports. All captures of a policy must
agree on token IDs and scores. The control and every peer retain their
correct answers as requirements. A candidate can change answers on
questions the references missed. The lossless comparison described below
still requires identical outputs.

The screen checks 384 questions in both orders. It records within-run
score drift, including historical captures. It compares two timing rounds
against `--peer`, separating first-token latency from the next 15 tokens
at 16, 128 and 512 input tokens. Each median excludes two warmups and
uses eight requests. The `slower` list identifies each missed comparison.
The `shared_peer_losses` list identifies questions every candidate missed.

Exit 0 lists policies for full replay in `replay`. Exit 1 means none
survived. Exit 2 indicates invalid input. No deployment is written.
A shortlist still requires independent checks of source fidelity,
live performance, memory and lifecycle behavior on target hardware.

### Compare paired service captures

Both single and paired bundles record explicit choices in the build
report's `execution` object. With only `--graph-rounding`, `prefill_tail`
is null. With neither option, the report omits `execution` and the worker
uses its defaults. A single report lists file hashes under `checkpoint`.
Paired reports list them under `checkpoints.pt2` and `checkpoints.onnx`.

For service comparisons, use an explicit `--prefill-tail` with
`hybrid-bundle --paired`. MuxRT's
`run-graph-sequential.sh` checks those settings against the checkpoint
and its imported options and adds both raw capture hashes to the report.
Pass that copy of `build.json` to the screen.

```sh
axonmill hybrid-screen questions.json samples.json \
    --peer peer.json --history earlier-peer.json --policy scalar control.json \
    --pair matrix native baseline/build.json baseline/pt2.json baseline/onnx.json \
    --pair matrix graph trial/build.json trial/pt2.json trial/onnx.json
```

Each `--pair` takes the tail setting, rounding mode, manifest and the two
captures in Torch Export then ONNX order. Use `native` without
`--graph-rounding` and `graph` with it. The latter appears as `graph:matrix`
in this example. A single control cannot qualify as a pair. The screen
rejects unequal checkpoint files, different weight or tokenizer hashes,
inconsistent declarations and reused timing traces. It compares both
frontends with the control, current peer and history, and requires equal
token IDs and scores between frontends. Timings are evaluated separately.

Archived reports can lack execution settings or capture hashes. In that
case the caller supplies the missing association. Check `build.declared`
and `build.captures` in the output. An unbound archive alone cannot
establish which runtime and settings produced a result.

### One reference process per graph import

For a memory-limited device, use the directory produced by MuxRT's
`run-graph-sequential.sh --fresh-peer`. Verify it first with MuxRT's
`check-alternating.sh` and keep the original directory intact.

```sh
axonmill hybrid-screen questions.json samples.json \
  --alternating "$RUN" --history previous-peer.json \
  --policy scalar direct-control.json
```

This mode reads both graph captures and both reference captures, checks
their digests against the build and comparison records, and recomputes
the medians. Each import must match or beat the adjacent reference in
every length, phase and round. Answers from either reference or earlier
history count toward retention. Output choices and scores must repeat
within and across processes. A successful screen still requires a full
release replay. The screen cannot certify the running binary, cache
configuration or provenance of the supplied records.

To test the same policy on a second set, add the following arguments to
the command above. Both directories accept raw JSON or gzip recordings.

```sh
--development-source development-source.json \
--alternating-holdout holdout.json source.json direct.json.gz "$HELD_RUN"
```

The two sets must have distinct IDs and prompts. Both runs must use the
same lowered checkpoints, policy and reference settings. Development
history applies only to development questions. Repeat `--holdout-history FILE`
for archived peer captures from the same holdout. These extend the set of
correct answers to retain. Only the adjacent peer sets the timing target.
Each order of each fresh
reference contributes correct answers to retain. A choice change rejects
the policy even if the score is unchanged. Both sets require original BF16
predictions from the same checkpoint manifest. Each capture lists the
source answers it lost in `lost_source`. The `lost_any` list counts each
miss once across source, peer and control (scalar on development, direct
on holdout). See the [two-panel replay](../evidence/alternating-panels/).

## Separate exports

```sh
python3 -m axonmill.compilers.hybrid_export "$CHECKPOINT" graphs --capacity 1024
for kind in pt2 onnx; do
  python3 -m axonmill.compilers.hybrid_plan "graphs/decoder.$kind" "$CHECKPOINT/tokenizer.json" "$kind"
done
```

The export contains two independent graph representations. Torch Export
uses registered custom operations. ONNX uses opset 24 and
org.axonmill.decoder version 1 for UnitRMS, GatedGQA and DeltaFilter.
The external initializers point into graphs/model.safetensors.
Deployment consumes just one graph, its tensors and a tokenizer.
No source checkpoint or model implementation is consulted during lowering.
The ONNX reader validates each external location, extent and type.
New exports record the BF16 type and two-dimensional shape of each
intermediate activation in ONNX `value_info`. The first axis tracks the
input token axis. Lowering infers widths from validated weight shapes and
operator semantics, including the value gate in DeltaFilter and the split
query in GatedGQA. A conflicting type, width or token axis fails before
checkpoint creation. Earlier graphs without these annotations still load.
These checks cover operator boundaries. They cannot establish the internal
accumulation precision or reduction order of a CUDA implementation.
The compiler consumes all nodes and validates the projection, residual,
normalization and feed-forward edges before producing muxrt_blocks_v1.
Both importers check the native target's width alignment, head counts,
vocabulary size and convolution length before publishing a checkpoint.
The rotary fraction must select an even, integral number of channels
between two and the head width. Export rejects fractional spans before
truncation can change the model. The runtime independently checks the
checkpoint when it loads the weights.

This is a bounded graph dialect. Generic unmodified exports with different
operator boundaries need their own rewrite rules. Use `python3 -m unittest
discover -s tests -p test_hybrid_plan.py` for CPU validation.

Token length is dynamic from 1 through the requested capacity for exports
with capacity greater than one. The ONNX sequence axis is named tokens
and the model metadata contains axonmill.max_tokens. Both importers
validate the sequence axis and bound. Execute a prompt at its original
length. Padding to capacity can change reduction order and predictions.

## Rotary factor parity

The native BF16 decoder probe rotates unit pairs at consecutive positions.
Compare its binary output against the same CUDA factors used in GatedGQA.

```sh
python3 -m axonmill.compilers.rotary_replay rotations.bin > rotations.json
```

The stream contains ten BF16 records in order, for widths 32, 64, 96,
128 and 256, each with bases 10000 and 10000000. Each record starts with
three little-endian uint64 values giving the base, 8192 rows and the width.
Each row stores cosine then sine halves. A valid comparison returns 1 if
any numerical difference is present and records the first affected row.
Check the exit status and the report together. This isolates positions and
frequency rounding. It does not compare attention outputs or model accuracy.

## Independent branch order

Both readers validate the serialized producer order and then walk the
dependencies of the logits in consumer operand order. Changing the order
of independent projection nodes, including computing the up projection
before the gate, yields the same block plan. Operand slots still define
the roles of Q, K, V and control matrices. The compiler never exchanges
inputs to an operation. Duplicate producers, forward references, cycles
and unused nodes fail before lowering. This covers graphs expressed using
the supported operator boundaries above.

## Frozen runtime regression

After recording the native runtime and compiler versions, run
`PYTHONPATH=. python tests/check_frozen_decoder.py NEW_DIRECTORY` on a CUDA
build machine. Use a fresh directory. The fixture defines a seven-layer
decoder using existing semantic operators. It saves the seeded weights,
exports both graphs, verifies identical compiled checkpoints, and emits
eleven prompts, full-prefix greedy predictions and the four highest
source logits per step. The source uses no native state or serving code.
Use the entire directory for the MuxRT verify-topology.sh regression.
This synthetic graph does not measure language quality or service speed.

## Testing a proposed padded shape

For a trusted causal export with one vocabulary vector per input position,
compare the last real position at its original length with the same position
after rounding up to a physical tile size. Choose a tile that fits the export
bound. Run the check offline on the device used for qualification.

```sh
python3 -m axonmill.compilers.prefix_shapes graphs/decoder.pt2 questions.json reloaded.json --tile 16 > shape.json
```

The original argmax must match every recorded reference ID in order.
The check does not read the gold answer field. It compares complete BF16
vectors and repeats padded requests with another suffix at the same shape.
Exit 1 with a complete report rejects the shape for exact replay. Passing
these probes alone cannot prove equivalence for arbitrary suffixes.

The [16-row probe](../evidence/prefix-shapes/tile16.json) on RTX 5060 Ti,
Qwen3.5-0.8B, Torch 2.14.0 and Transformers 5.25.1 extended 349 of 384
prompts. Of those, 346 changed logits and 20 changed the selected ID.
Switching all added tokens between ID 0 and ID 1 at fixed length changed
no observed logits. Keep original row counts for this graph. The probe
uses the trusted export with the reference recurrence implementation.

## Can shape-based dispatch retain all required answers?

Pass `--coverage-tile 16` to `graph_trial` to compute optimistic loss
bounds after validating the candidate replay and reference panels. The
report considers one fixed plan, lengths rounded up to powers of two,
three tail categories (full, up to half a tile, or larger), and paired
length and tail categories. For each group take the smallest observed
number of missing required answers and sum these minima. A nonzero result
rules out even an ideal dispatcher with one of the supplied plans per
group on that panel.

The bound ignores timing, invalid outputs and switching costs. It is not
an accuracy estimate on unseen inputs. No plan assignment is produced.
The ordinary eligibility and timing decisions still use complete trials.

## Comparing schedules with greedy scores

For native workers that return greedy log probabilities, collect quality.json
with `quality.sh --scores HOST CHECKPOINT QUESTIONS` in the MuxRT decoder
panel. The recorder requests both orders and requires every selected ID and
score to agree. AxonMill validates the score column before screening and
keeps different score sequences in separate timing groups. Otherwise a
faster plan with different numerical behavior could eliminate a slower
one that preserved the original scores. Scores must be finite and at most
zero. Older ID-only captures remain comparable within their own groups.
No score can compensate for losing a required answer.

### Reproduce the frozen numerical reference

Use a trusted Torch Export from the same build and the original question and
source files. Include the second live graph capture separately from history.

```sh
python -m axonmill.compilers.graph_trial prompts.json questions.json source.json \
  paired/pt2 candidate --repeat-peer paired/onnx/quality.json \
  --verify-source graphs/decoder.pt2 --screen-only
```

Append the applicable `--history` entries. The replay checks **every** source
choice, including incorrect choices. A changed choice disqualifies all
candidates without modifying the required answers. A matching replay alone
does not certify weight identity, token scores, throughput or native accuracy.
Without the replay flag the tool only uses the supplied source answers.

The reference delta scan in hybrid_export uses a 64-row FP32 causal solve.
Q and K become FP32 before normalization. The scan rounds its output to the
value dtype. Transformers is only needed to load the original model for
export. A trusted exported graph can be replayed without Transformers or FLA.
The PyTorch version and CUDA stack still affect numerical results. Check the
program and operator digests, framework versions, scan and reduction policy
in `source_replay`. Keep the frozen choices when an environment disagrees.

### Greedy ranking diagnostics

Run `python -m axonmill.compilers.rank_alignment PANEL SOURCE CANDIDATE NATIVE PEER --live PAIRED_QUALITY`.
Repeat --live for the other graph and --history for earlier independent
captures, using the same files as graph_trial. The first live capture supplies
the peer token and forward score for every question. CANDIDATE is the
forward/reverse quality report for the worker under test.

NATIVE and PEER are JSON Lines in panel order followed by its reverse.
Each native line is a list of [token, raw logit] pairs. Each peer line has
token, lp and top, where top contains [token, log probability] pairs.
Use a fixed width of at least two, sorted by descending score and ascending ID.
Keep the peer's actual selected token on ties. Native rankings must repeat
exactly. The diagnostic records peer ranking drift even if the ID is stable.

Within each row, subtract scores from the maximum so log-softmax offsets
cancel. A missing ID has an unknown gap bounded below by the gap to the last
returned token. Only positive lower bounds prove a selection cannot be
recovered by changing the tie policy. This command has no promotion path.
Use graph_trial and installed service checks for acceptance.

For an engine upgrade, pass `--preserve-local` to `graph_trial` with
the installed release as the reference directory. The local side of its
verified quality capture supplies the prior choices. The report separates
lost and gained answers, changed choices and changed selected-token log
probabilities. An unscored trial reports null for the last count. Losing
a prior correct answer blocks promotion even when aggregate accuracy
increases. Independent peer and source checks still apply.

## Reject a candidate before measuring throughput

Use `axonmill.compilers.rejection.reject` on the build machine. Pass the
original panel bytes, the frozen source report, verified peer reports,
a callable for one fixed graph plan and optional archived captures via
`history=`. The callable receives a tuple of input token IDs and returns
one greedy token ID. Start each prompt with clean state.

The compiler prioritizes disagreements among independent sources. A
wrong choice on a required positive returns `rejected`. An invalid token
or inconsistent capture raises an error. The only other outcome is
`needs_full_replay`, which requires the entire panel in both orders,
the source and live peer checks, latency, memory and lifecycle tests.
Never use the ordering of these probes to route a serving request.
Results on a panel used to select a precision policy are in-sample.

## Compare a lossless plan across checkpoints

Use the offline screen when a compiler or device plan promises to preserve
outputs exactly. Run the same checkpoints with the original and candidate
plans using the [sequential runner](https://github.com/WarpFoundry/MuxRT/blob/main/docs/benchmarks.md#check-both-sequential-runs).
Match each report to its weight manifest before passing it to the screen.
The original 2B and 4B reports share a tokenizer and panel, so those hashes
alone cannot identify the model.

```sh
base="$MUXRT_SOURCE/replays/evidence/graph-checkpoint"
control="$base/hyperflare-bf16/direct-2b-4b"
python -m axonmill.compilers.sequential questions.json "$base/hyperflare-baseline/samples.json" \
  --case 2B "$control/local2.json" "$control/peer2.json" new-run/local2.json \
  --case 4B "$control/local4.json" "$control/peer4.json" new-run/local4.json
```

Each case supplies a name, native control, independent peer and candidate.
Append `--history NAME EARLIER_PEER` once per prior capture of the same
checkpoint. Every capture must match the labels, order, tokenizer, timing
panel and sampling settings. The caller must verify the actual weights.
Unknown case names fail before scoring. `peer_losses` covers the current
peer. `required_losses` counts each missed question once across all
peers, in panel order. `inherited_peer_losses` is the subset also missed
by the native control. `score_drift` records within-run changes by capture
using question IDs and zero-based timing indices. Prior captures are
numbered from zero in argument order within each case.

The screen checks answer IDs and log probabilities in both orders, plus
every generated token and score in both timing rounds. It identifies lost
control answers separately from peer answers that the control already
missed. Any drift or missed peer answer rejects the matrix. An unchanged
candidate without losses still needs a full replay. Check latency separately
in MuxRT. This screen cannot qualify a plan or estimate accuracy on new data.

## Isolate interacting plan changes

For two independent changes, keep a native control, one run per change and
one run with both. Record one prediction for every question, in order.
Use the same checkpoint digest, device, service settings and compiler flags.
Validate these identities separately before comparing files. Each capture
contains `quality_sha` (SHA-256 of the original question file), `tokenizer`
and ordered `rows` with `id`, greedy `token` and its log probability `score`.

```sh
python -m axonmill.compilers.ablation questions.json control.json peer.json \
    left.json right.json both.json
```

The report counts changed choices and losses against each reference.
`joint_only` counts changes seen only when both options are active.
`cancelled` counts choices that return to the control when the options
are combined. Neither number establishes accuracy on unseen questions.
Single-order diagnostic runs cannot qualify a deployment.

## Compare greedy scores across worker builds

Use `axonmill.compilers.cross_checkpoint` with repeated `--score-boundary`
arguments to test whether numerical differences cluster near execution
plan transitions. For example, `--score-boundary 256 --score-boundary 513`
groups prompts into 1–255, 256–512 and 513 or more tokens. Specify the
thresholds in increasing order. The [three-checkpoint example](../evidence/precision-interactions/prefill-boundaries/)
includes the captures, full command and verification procedure.

For `--case` peer inputs and `--history`, pass a new MuxRT paired
`quality.json` directly. AxonMill checks the greedy sampling counters,
the loopback port and both answer passes. It reports peer log probability
changes even when both passes return identical IDs. Existing row captures
remain supported. See the [paired example](../evidence/precision-interactions/paired-scores/).

Within each checkpoint and length range, the report measures mean absolute
error in greedy log probability against the peer. Every worker and the
control use exactly the same questions. Rows with observed peer score drift
are counted separately, then rows where any run chose a different token.
An empty common set returns null. Changing the set of workers can change
the comparison population. A missing reverse pass cannot establish stability.

Answer retention still covers every row. Score bands do not participate in
the acceptance decision, and a lower error cannot offset a lost answer.

For repeated peer deployments, supply one `--history KEY EARLIER_PEER`
per earlier capture. Verify the weights before attaching a capture that
lacks a checkpoint digest. The current peer remains the reference for
score bands and `lost_peer`. With history, `required_losses` lists the
distinct missed answers across all peers for the checkpoint. Any loss
rejects the whole worker. `unreachable_peer_answers` counts required
answers missed by the control and every candidate. A positive count
rules out the entire set, even if a different candidate could be chosen
for each row. A zero count alone cannot qualify a worker.

The history report separates within-run reverse score changes from
differences between builds. Scores across builds are compared only when
both peers selected the same token. See the [three-checkpoint screen](../evidence/precision-interactions/whole-prefill/).

## Locate changes in greedy choices across graph stages

To study one transformation, run it on successively longer prefixes of
the same ordered stages. At each cut, execute the rest of the graph
unchanged and record the final top candidates. This measures the effect
on the output. It does not expose the peer's hidden activations.

```sh
python -m axonmill.compilers.stage_effects questions.json control.json peer.json \
    candidate.json trace.json.gz
```

The three endpoint captures use the same panel format as the offline
ablation screen. The candidate also identifies its worker and checkpoint
manifest by SHA-256. The compressed JSON trace contains the following.

- `quality_sha`, `checkpoint_sha256`, `candidate_sha256` and `probe_sha256`
  identify the panel, source manifest, candidate worker and probe worker.
- `stages` lists unique names in execution order. `width` is the number of
  ranked tokens at each cut. `max_tokens` sets the inclusive prompt limit.
- `rows` contains all eligible questions in panel order followed by reverse
  order. Each row has an `id`, the full candidate's greedy log probability
  in `score`, and `rankings` for the control followed by each successive
  cut. Each ranking contains pairs of token ID and logit, ordered by
  descending logit and then ascending ID.

The command rejects changed endpoints or any ranking difference between
the two passes. `first_rank_change` includes score changes with no change
of winner. `strict_transitions` excludes switches involving a top tie.
`lost_peer_below_max` counts only peer answers proven to score below the
native maximum. The report cannot qualify a build or justify assigning
different cuts to individual prompts.
