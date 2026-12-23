# Diagnostics and experimental strategies

These experiments use separate protocols and dependencies. Start with the [decoder qualification rules](decoder.md#qualification-rules) for current release work.

The [BF16 reduction replay](../evidence/precision-interactions/reduction-replay/) compares first-mixer errors and full-panel answer retention for two execution plans. Both plans were rejected.

See [denoising step export](denoiser.md) for the independent Diffusers graph adapter.

The [catalog runner](catalog.md) screens five standalone candidates for model and device compatibility. The [strategy review](strategy-review.md) records why each is included, the measured results and which upstream methods merit integration.

The default fidelity ceiling is a sample-weighted mean KL of 0.005 against the base model (samples have equal weight). The default Blackwell search uses 96 fixed samples per candidate and 512 for independent confirmation, with separate ceilings on flat inputs and agent trajectories. This historical catalog study used the entire bank for its final evaluation. Reference self-replay calibrates the measurement. P95 and maximum sample KL are reported. Promotion requires meeting the fidelity ceiling and improving both measured phases. Weights, architecture sources and generated operators belong to the exported package. Large artifacts live outside Git.

See the [workflow](workflow.md) for setup and deployment and the [quantization policy](quantization.md) for candidate selection and the fidelity budget.

The [kernel comparison](kernel-strategies.md) defines matched Triton, TVM and cross-operator fusion experiments.

The [full-depth CUDA study](https://github.com/WarpFoundry/AxonMill/blob/main/evidence/fivefold/README.md) records paired timings, held-out KL and replay commands for the fivefold throughput target.

## Greedy prefix diagnostics

Run `python -m axonmill.compilers.prefix_alignment prompts.json first.json candidate.json`
with a paired timing report and one or more named native traces from the same
prompt panel. The local baseline participates in every comparison. A different
ID ends that run's prefix even if later IDs match. Log probability errors use
only positions in the prefix shared by every run and the independent peer.
Compare errors within a single invocation. Adding a candidate can change the
denominator. These diagnostics cannot establish answer retention or speed.

Run `python -m axonmill.compilers.graph_trial prompts.json questions.json source.json reference/ trial/`
to check one or more native trial directories. Supply paired first.json and
quality.json in reference/. Each trial contains trace.json, device.json and
quality.json from the same worker and checkpoint. The checker verifies the
panels, device first IDs and replay order, computes warm medians from raw
intervals, and exits nonzero if no candidate retains all required answers.
The caller must verify build identity. Passing only permits further service tests.
The observed_schedules field groups trials with matching generated IDs,
log probabilities and question answers. The frontier lists schedules for
which no other member matches or improves every measured device median
and improves at least one. These groups describe the supplied panels only.
A group can contain only rejected trials. Use ready_for_service_test to
select eligible members of the measured frontiers.

Add --history QUALITY for each archived greedy capture from the same
checkpoint and hardware. The report fingerprints these files. Correct
peer choices from any archive remain mandatory. Historical local workers
are never ranked against a live run. Archives cannot replace live evidence.
Use --screen-only before collecting trace.json and device.json. This reads
only the quality reports from the reference and candidate directories,
returns ready_for_timing, and exits 1 when that list is empty. Repeat the
same history arguments for the measured run. Use retention --peer for
strict stability checks across fresh repeats of the same experiment.

With four distinct trial directory names, add
`--interaction BASE LEFT RIGHT JOINT` to compare two changes alone and
together. The caller supplies the design and verifies which changes each
build includes. Counts compare first choices on the same question IDs.
`joint_only` counts changed choices when both individual runs matched the
base. `restored` counts returns to the base after either change alone
diverged. `novel_joint_choice` counts joint choices absent from all three
other runs, including the joint-only cases. These diagnostics ignore the
answer key and have no effect on eligibility.

For a BF16 decoder combining attention and gated delta blocks, see [verified hybrid checkpoints](hybrid.md).

## Hybrid operand replay

Run the MuxRT diagnostic build on a private machine with the same block
checkpoint. Use the trace directory from its check-operands.sh test.

```sh
python -m axonmill.compilers.hybrid_replay CHECKPOINT TRACES/{13,16,128,512}.bin
```

For final blocks, replay reads the live row count from the recorded query
or gated output. A partial scalar feed-forward tile may contain just the
last row on SM120. Older workers keep the entire remainder. Complete
tiles and matrix feed-forward plans must retain the original row count.
Keys, values and recurrent inputs still cover the whole prompt. The
`rounding` and `prefill_tail` options describe execution and have no
corresponding weight tensors.
See the [SM120 terminal block measurements](../evidence/precision-interactions/final-rows/).
For batches of independent prompts, [compare terminal activations](../evidence/precision-interactions/last-rows/) with the original model and reapply its output head.

Each reference operation consumes the preceding native operands, so an
earlier rounding difference does not automatically count in later layers.
The feed-forward comparison and `gqa_with_projections` include their input
projections. With a recent MuxRT operand capture, `query`, `key` and `value`
measure the three projections directly. The `gqa` comparison runs reference
attention on the recorded projections. `gqa_projection_effect` compares
reference attention using recorded and recomputed projections. These
counts can overlap. Only the live query rows are compared in the last
block. See the [paired replay](../evidence/precision-interactions/attention-operands/).
The head comparison uses the observed final hidden row. The reported
selected ID comes from the recorded logits. Verify checkpoint digests and
selected IDs against the capture run. These measurements describe local
differences from the export operations, not task accuracy or peer internals.
Treat the binary files like private model inputs and delete after replay.

For a trusted, matching Torch Export graph, append `--program decoder.pt2`.
Replay checks the plan and parameter bytes, then runs the exported suffix
from each complete block input and post-mixer residual. Each entry in
`runs[].suffixes` has a `from_input` prediction and, when all rows were
captured, a `from_post` prediction. A change between adjacent cuts shows
sensitivity to replacing that interval, including interactions with
preceding errors. It cannot identify a single faulty operation.

The reference disables reduced-precision BF16 matrix reductions by
default. Use `--allow-bf16-reduction` to match an export run with that
PyTorch option enabled. The report records this setting. It affects
both local and suffix comparisons and never changes the native trace.

Run `python -m axonmill.compilers.reduction_audit decoder.pt2 questions.json reloaded.json`
to measure the effect over an entire ordered panel using the same trusted
program. Lost and gained IDs describe the change from allowing to disabling
reduced-precision BF16 matrix reductions. The frozen reference stays intact.

For a single MuxRT residual trace spanning multiple prefill windows or
greedy steps, pass `--program decoder.pt2 --sequence-steps N` to
`hybrid_replay`. Set N to the expected number of outputs per file. This
mode checks segment continuity and decoded embeddings, then replays from
each block input on the final prefix. Compare the per-layer residual and
last-logit digests against a fresh run of the same complete prefix.
