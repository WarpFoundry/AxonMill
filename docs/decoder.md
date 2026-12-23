# Decoder planning and qualification

Run the commands below from the repository root. For a supported Qwen3.5 checkpoint, start with [hybrid export](hybrid.md).

## Qualification rules

The [offline graph frontends](../builders/README.md) now ship here. Install them into a private build prefix before using a native MuxRT worker archive.

[Independent continuation checks](https://github.com/WarpFoundry/AxonMill/tree/main/evidence/decoder-continuations/) cover both built-in and external proposals.

The current release target is **autoregressive inference on one NVIDIA GPU**.
Qualify BF16 before evaluating FP4. Use both Torch export and ONNX for
the same checkpoint. Keep diffusion and mixed-service experiments outside
this milestone.

**Primary target.** Reach Hyperflare on the same GPU and checkpoint without losing accuracy. Compare first-token and next-15-token median latency separately at 16, 128 and 512 input tokens for both graph sources. Require equivalent service timing and no lost correct answers. A mixed-precision run with FP8 KV cannot qualify BF16.

When screening multiple checkpoints with `axonmill.compilers.cross_checkpoint`,
supply `--source KEY SOURCE` for each checkpoint to enforce the same source
answer check as the paired runtime benchmark. Any lost original answer
rejects the worker, even when both the control and Hyperflare missed it.
Without source captures the screen only covers control and peer answers.

AxonMill proposes and evaluates plans offline. MuxRT executes them and
owns live scheduling, KV state and continuation. Verify that incremental
generation matches fresh-prefix execution and test concurrent sessions
before comparing native MuxRT against Hyperflare. Match weights, precision,
pruning, sampling, speculation and prefix reuse across engines.

AxonMill describes recurrent state, causal convolution history and KV updates in graph contracts. MuxRT owns their lifetime. See the [joint qualification](https://github.com/WarpFoundry/AxonMill/tree/main/evidence/qualified-0.1.0/) for the package hashes and the distinction between export and serving checks.

### Screen candidates before timing on CUDA

Use MuxRT's `capture-worker.sh --cuda` for the native control and every
candidate. Add `--timing-shortlist` to the cross-checkpoint command with
a source and peer history for each checkpoint. Supply the control again
as a candidate if it should also be considered for timing.

The screen checks the host digest, GPU model, compute capability, driver,
memory and deployment limits. It rejects mixed targets and requires
forward and reverse responses. Each entry in `eligible_by_checkpoint`
maps a checkpoint manifest digest to the digests of complete workers
that retained every required answer. An empty list means no candidate
is ready for timing. The output never assigns a worker to a prompt.

`covered` indicates whether every checkpoint has a candidate. It does
not certify speed, memory use, peer repeatability or a shared worker.
The command still returns 1 if no one worker passes every checkpoint
or the reference has within-run score drift. See the
[three-checkpoint example](../evidence/precision-interactions/cuda-shortlist/).

For an installed runtime, add `--graph-pair WORKER KEY CAPTURE` for
every candidate and checkpoint when using `--timing-shortlist`. Generate
CAPTURE with MuxRT's `capture-graphs.sh` and both outputs from the same
[paired export](hybrid.md#one-deployable-checkpoint). Use the same trusted
source checkpoint as for the direct capture. The evaluator checks
the two lowered manifests and compares the panel, host, worker, CUDA
target and every answer and log probability against direct loading.
An incomplete or inconsistent pair fails before a shortlist is emitted.
Matching imports can still fail retention against the original or peer.

## Compile a decoder

The checkpoint exporter captures the original forward. For a custom module
with compatible operations, use [forward capture](prefix-plan.md#capturing-a-local-forward)
to produce both graphs without a model-family adapter.

Build the [standalone optimizer](strategies.md#portable-optimizer-executable)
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
[`--auto-tune --max-session-mib 128`](prefix-plan.md#automatic-decoder-tuning)
in place of `--fast-decode`. Adjust the session
workspace budget for the checkpoint and device.

For a ready-to-run directory with native text generation, [bundle the runtime](prefix-plan.md#bundle-the-runtime) with the checkpoint.

Start from a [local BF16 checkpoint](prefix-plan.md#build-from-a-local-checkpoint) or build a [matched Torch and ONNX decoder pair](prefix-plan.md#build-a-matched-decoder-pair) with the standalone optimizer and replay it without rebuilding.

[Select batch width at fixed concurrency](prefix-plan.md#choose-a-batch-width-at-fixed-concurrency) with `--max-sessions 4 --max-session-mib 1024 --measure-widths 2 4`.
[Measure whole decoder plans on the target GPU](prefix-plan.md#select-a-decoder-plan-on-the-target-gpu) with `--measure-plans screen.json holdout.json`.

[Fit measured candidates to a session budget](prefix-plan.md#fit-measured-plans-to-a-session-budget) with `--compact-diagnostics` or `--pack-scratch`.

[Compare optional linear backends](prefix-plan.md#compare-optional-linear-backends) with `--linear-provider cublas-prefill`, `cublas-decode` or `cublas` in a measured plan build.

[Check the packaged BF16 parameters](prefix-plan.md#audit-checkpoint-weights-before-publishing) with `--audit-weights` before evaluating a tied decoder.

For delivery, [keep a single deployment](prefix-plan.md#single-deployment-from-two-sources) after checking both sources.

Add [optional text completion](prefix-plan.md#optional-native-text-completion) to package the checkpoint tokenizer with both deployments.

Use the [decoder check](prefix-plan.md) and `promote-decoder-v2`
for the external comparison. Require no accuracy loss, first-token and
decode parity at every tested length in each launch order, and passing
memory checks. An internal speedup or a passing mixed-service report
alone cannot qualify a decoder.

For measured plans, [recompute the internal choice with the external results](prefix-plan.md#replay-plan-selection-with-both-external-comparisons) using `--selection`.

Run [cross-checkpoint qualification](prefix-plan.md#check-multiple-checkpoints) with
`check-decoder-suite-v1` to identify failures that recur across graphs.

## Extension points

AxonMill is an offline optimization framework. A graph rewrite, a fixed
policy, a feedback-driven search or an external optimizer can produce
deployment candidates. The roadmap keeps these methods interchangeable.
The stable boundary with MuxRT is the checked deployment artifact. Serving
does not depend on the optimizer or its Python callbacks.

Build the [standalone graph optimizer](strategies.md#portable-optimizer-executable) to run joint release checks outside the checkout.
Replace individual steps through the [external strategy protocol](strategies.md#external-strategy-protocol) without rebuilding the optimizer.
See [promotion after measurement](strategies.md#promotion-after-measurement) to screen decoder trials and publish only a qualified native deployment.

See [offline optimization strategies](strategies.md) for the proposal,
inspection, adaptive search and selection interfaces. The existing catalog
of quantization, pruning and kernel experiments has a separate evaluation
workflow using RSI-evaluator. Those experiments do not define the graph API.
See [custom Torch and ONNX operators](strategies.md#one-registry-for-torch-and-onnx) for explicit pre-import decomposition rules.
See [offline prefix planning](prefix-plan.md) for the graph compiler boundary, Torch and ONNX input workflow, and independent checks.

## Earlier vLLM and SGLang regression results

On 2026-12-22 the [two-checkpoint check](prefix-plan.md#check-multiple-checkpoints)
reproduced the plan choices for both Torch Export and ONNX. Neither
checkpoint passed external qualification. In MuxRT preview 2b25b545,
first-token latency passed 8 of 12 comparisons, decode passed 2 of 12
and peak memory passed 4 of 4. Both checkpoints lost peer-correct answers.
The 28 and 16 measured plans produced no consistent candidate across
the estimated timing targets. Use `--plan-coverage` to inspect this
comparison. Prioritize new execution capabilities shared across graphs
and check numerical behavior before retuning. The paired report is in
MuxRT under `replays/evidence/graph-checkpoint/text-suite/`.
