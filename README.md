# AxonMill

## Install and prepare a local checkpoint

AxonMill 0.1.0 prepares BF16 text checkpoints offline for MuxRT 0.2.0.
Use Linux x86_64 and Python 3.12 on the build machine. The serving machine
only needs the native MuxRT runtime, a compatible NVIDIA driver and the
prepared model directory. Use trusted local weights and graphs.

From the repository root or unpacked source distribution, run

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install '.[graph]'
axonmill --version
axonmill hybrid-bundle "$HOME/models/Qwen3.5-0.8B" verified --capacity 1024 > build.json
```

For a wheel, install `'./axonmill-0.1.0-py3-none-any.whl[graph]'` instead.
The base wheel without extras provides the portable planner. The graph extra
adds Torch, Transformers, ONNX and SafeTensors. Use a new output directory.
Allow disk space for two temporary weight copies. The report contains
the digests of both graphs and the generated checkpoint.

Copy the entire verified directory to the runtime machine. From the
extracted MuxRT runtime directory, run

```sh
bin/muxrt chat /path/to/verified "What is the capital of France?" 16
```

| Source checkpoint | PT2 and ONNX | Native output |
|---|---|---|
| Qwen/Qwen3.5-0.8B | Verified | muxrt_blocks_v1, text only |
| Qwen/Qwen3.5-4B | Verified | muxrt_blocks_v1, grouped recurrence, text only |

Direct model support in MuxRT can be wider than this exporter. Other
architectures, FP4, multimodal inputs and experimental optimization strategies
are outside this release scope. No Hyperflare equivalence is claimed.

Use `axonmill hybrid-export --help` to save the two graphs separately and
`axonmill hybrid-plan --help` to compile one. See [hybrid export](docs/hybrid.md)
for the tensor checks, graph restrictions and replay procedure.

## Development and qualification

Run `python -m unittest discover -s tests -t .` and
`python -m unittest discover -s builders/graph -t .` from the source root.
For experimental CUDA tests install `.[graph,gpu-tests]` in a separate
environment. Device-specific checks can skip when prerequisites are absent.

The [offline graph frontends](builders/README.md) now ship here. Install them into a private build prefix before using a native MuxRT worker archive.

[Independent continuation checks](evidence/decoder-continuations/) cover both built-in and external proposals.

The current release target is **autoregressive inference on one NVIDIA GPU**.
Qualify BF16 before evaluating FP4. Use both Torch export and ONNX for
the same checkpoint. Keep diffusion and mixed-service experiments outside
this milestone.

**Primary target.** Reach Hyperflare on the same GPU and checkpoint without losing accuracy. Compare first-token and next-15-token median latency separately at 16, 128 and 512 input tokens for both graph sources. Require equivalent service timing and no lost correct answers. A mixed-precision run with FP8 KV cannot qualify BF16.

AxonMill must represent recurrent state, causal convolution history and KV updates through graph contracts. MuxRT owns their lifetime. Use Qwen3.5-0.8B as a validation case. Use the MuxRT installation verdict for the exact runtime and builder digests. A successful graph export alone does not qualify the serving runtime.

**Earlier vLLM and SGLang regression results (2026-12-22).** The [two-checkpoint check](docs/prefix-plan.md#check-multiple-checkpoints)
reproduced the plan choices for both Torch Export and ONNX. Neither
checkpoint passed external qualification. In MuxRT preview 2b25b545,
first-token latency passed 8 of 12 comparisons, decode passed 2 of 12
and peak memory passed 4 of 4. Both checkpoints lost peer-correct answers.
The 28 and 16 measured plans produced no consistent candidate across
the estimated timing targets. Use `--plan-coverage` to inspect this
comparison. Prioritize new execution capabilities shared across graphs
and check numerical behavior before retuning. The paired report is in
MuxRT under `replays/evidence/graph-checkpoint/text-suite/`.

AxonMill proposes and evaluates plans offline. MuxRT executes them and
owns live scheduling, KV state and continuation. Verify that incremental
generation matches fresh-prefix execution and test concurrent sessions
before comparing native MuxRT against Hyperflare. Match weights, precision,
pruning, sampling, speculation and prefix reuse across engines.

The checkpoint exporter captures the original forward. For a custom module
with compatible operations, use [forward capture](docs/prefix-plan.md#capturing-a-local-forward)
to produce both graphs without a model-family adapter.

Build the [standalone optimizer](docs/strategies.md#portable-optimizer-executable)
with `--decoder-only` to match MuxRT's autoregressive packages.
From the repository root, run the graph optimizer directly.

```sh
python3 -m axonmill decoder-v1 --help
python3 -m axonmill decoder-v1 --muxrt /path/to/bin/muxrt \
  --checkpoint /path/to/checkpoint --capacity 640 --fast-decode \
  --audit-weights --output ./pair
```

Install the matching MuxRT builder alongside the host for import. The source
command builds the same temporary executable as `build_optimizer --decoder-only`.
Receipts identify that exact planner. Use `python3 -m axonmill --full` before
the command to reproduce a full build from the same revision. The existing
`denoiser-v1` and `verify-v1` commands choose the full build automatically. Keep the standalone executable for later verification
if the checkout will change. Existing catalog and experiment commands still work.

For hardware-guided planning on one GPU, use
[`--auto-tune --max-session-mib 128`](docs/prefix-plan.md#automatic-decoder-tuning)
in place of `--fast-decode`. Adjust the session
workspace budget for the checkpoint and device.

For a ready-to-run directory with native text generation, [bundle the runtime](docs/prefix-plan.md#bundle-the-runtime) with the checkpoint.

Start from a [local BF16 checkpoint](docs/prefix-plan.md#build-from-a-local-checkpoint) or build a [matched Torch and ONNX decoder pair](docs/prefix-plan.md#build-a-matched-decoder-pair) with the standalone optimizer and replay it without rebuilding.

[Select batch width at fixed concurrency](docs/prefix-plan.md#choose-a-batch-width-at-fixed-concurrency) with `--max-sessions 4 --max-session-mib 1024 --measure-widths 2 4`.
[Measure whole decoder plans on the target GPU](docs/prefix-plan.md#select-a-decoder-plan-on-the-target-gpu) with `--measure-plans screen.json holdout.json`.

[Fit measured candidates to a session budget](docs/prefix-plan.md#fit-measured-plans-to-a-session-budget) with `--compact-diagnostics` or `--pack-scratch`.

[Compare optional linear backends](docs/prefix-plan.md#compare-optional-linear-backends) with `--linear-provider cublas-prefill`, `cublas-decode` or `cublas` in a measured plan build.

[Check the packaged BF16 parameters](docs/prefix-plan.md#audit-checkpoint-weights-before-publishing) with `--audit-weights` before evaluating a tied decoder.

For delivery, [keep a single deployment](docs/prefix-plan.md#single-deployment-from-two-sources) after checking both sources.

Add [optional text completion](docs/prefix-plan.md#optional-native-text-completion) to package the checkpoint tokenizer with both deployments.

Use the [decoder check](docs/prefix-plan.md) and `promote-decoder-v2`
for the external comparison. Require no accuracy loss, first-token and
decode parity at every tested length in each launch order, and passing
memory checks. An internal speedup or a passing mixed-service report
alone cannot qualify a decoder.

For measured plans, [recompute the internal choice with the external results](docs/prefix-plan.md#replay-plan-selection-with-both-external-comparisons) using `--selection`.

Run [cross-checkpoint qualification](docs/prefix-plan.md#check-multiple-checkpoints) with
`check-decoder-suite-v1` to identify failures that recur across graphs.

AxonMill is an offline optimization framework. A graph rewrite, a fixed
policy, a feedback-driven search or an external optimizer can produce
deployment candidates. The roadmap keeps these methods interchangeable.
The stable boundary with MuxRT is the checked deployment artifact. Serving
does not depend on the optimizer or its Python callbacks.

Build the [standalone graph optimizer](docs/strategies.md#portable-optimizer-executable) to run joint release checks outside the checkout.
Replace individual steps through the [external strategy protocol](docs/strategies.md#external-strategy-protocol) without rebuilding the optimizer.
See [promotion after measurement](docs/strategies.md#promotion-after-measurement) to screen decoder trials and publish only a qualified native deployment.

See [offline optimization strategies](docs/strategies.md) for the proposal,
inspection, adaptive search and selection interfaces. The existing catalog
of quantization, pruning and kernel experiments has a separate evaluation
workflow using RSI-evaluator. Those experiments do not define the graph API.
See [custom Torch and ONNX operators](docs/strategies.md#one-registry-for-torch-and-onnx) for explicit pre-import decomposition rules.
See [offline prefix planning](docs/prefix-plan.md) for the graph compiler boundary, Torch and ONNX input workflow, and independent checks.
See [denoising step export](docs/denoiser.md) for the independent Diffusers graph adapter.

The [catalog runner](docs/catalog.md) screens five standalone candidates for model and device compatibility. The [strategy review](docs/strategy-review.md) records why each is included, the measured results and which upstream methods merit integration.

The default fidelity ceiling is a sample-weighted mean KL of 0.005 against the base model (samples have equal weight). The default Blackwell search uses 96 fixed samples per candidate and 512 for independent confirmation, with separate ceilings on flat inputs and agent trajectories. Final release qualification uses the entire bank. Reference self-replay calibrates the measurement. P95 and maximum sample KL are reported. Promotion requires meeting the fidelity ceiling and improving both measured phases. Weights, architecture sources and generated operators belong to the exported package. Large artifacts live outside Git.

See the [workflow](docs/workflow.md) for setup and deployment and the [quantization policy](docs/quantization.md) for candidate selection and the fidelity budget.

The [kernel comparison](docs/kernel-strategies.md) defines matched Triton, TVM and cross-operator fusion experiments.

The [full-depth CUDA study](evidence/fivefold/README.md) records paired timings, held-out KL and replay commands for the fivefold throughput target.

### Greedy prefix diagnostics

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

For a BF16 decoder combining attention and gated delta blocks, see [verified hybrid checkpoints](docs/hybrid.md).

### Hybrid operand replay

Run the MuxRT diagnostic build on a private machine with the same block
checkpoint. Use the trace directory from its check-operands.sh test.

```sh
python -m axonmill.compilers.hybrid_replay CHECKPOINT TRACES/{13,16,128,512}.bin
```

Each reference operation consumes the preceding native operands, so an
earlier rounding difference does not automatically count in later layers.
The GQA and feed-forward comparisons include their input projections.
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
