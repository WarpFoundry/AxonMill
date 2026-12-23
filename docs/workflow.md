# Run a hardware qualification

Historical workflow for the earlier interpreter-based worker. Current native MuxRT packages cannot load that adapter. Use [hybrid export](hybrid.md) for BF16 deployment.

AxonMill builds a MuxRT ABI 1 Python model package. The included worker supports token scoring, greedy cached generation and templated chat on CUDA. The Blackwell profile exercises the text path of Qwen3.5-0.8B. Each weight transform or operator declares its own supported model layouts. Other architectures may require another worker or transform and tokenizer-specific panels.

## Environment

Use a local MuxRT release with the Python worker and fixed CUDA grants, an RSI-evaluator checkout with its frozen quality and LongBench data, and an NVIDIA driver. The pilot used Linux x86-64, CUDA SM 120, PyTorch 2.8.0+cu128, Transformers 5.5.4, Triton 3.4.0, TVM 0.26.dev246 and the installed linear-attention kernels. Install safetensors, tokenizers, curl, a C++ compiler and a CUDA toolkit with driver headers and stubs. TVM and Triton may use separate Python environments. The exported fused package needs the compatible worker environment, CUDA driver and Triton for JIT operators. TVM itself is only needed when building its cubin. The weight-only seeds use torchao 0.13.0 during packing and in the MuxRT model worker. A BF16-only release can run without torchao.

For paired screening, the RSI checkout must provide native MuxRT socket endpoints
and the optional speed request window log. The optimizer starts the model workers
and passes the socket to RSI. The deployed model does not start the optimizer or
the evaluator. Custom search panels can set `answer_window` in the quality
dataset to bound the number of answer positions; confirmation panels retain
their independent samples and score scope.


For a new search use the [curated catalog runner](catalog.md). The following explicit settings reproduce the earlier seeded Blackwell experiment. Run from the AxonMill checkout.

```sh
export MUXRT_BIN=/path/to/muxrt
export RSI_ROOT=/path/to/RSI-evaluator
export WORKER_PYTHON=/path/to/model-worker/python
export AXONMILL_TRITON_PYTHON="$WORKER_PYTHON"
export AXONMILL_TVM_PYTHON=/path/to/tvm/bin/python
export CUDA_HOME=/path/to/cuda
export OMP_NUM_THREADS=8
"$WORKER_PYTHON" -m axonmill optimize /models/Qwen3.5-0.8B \
    --hub Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 \
    --settings profiles/blackwell-text.json \
    --workspace /experiments/qwen-08b --output /releases/qwen-08b
```

Supply a single safetensors file or a checkpoint directory. Sharded input needs its index. Acquisition resolves the Hub revision and fetches the architecture from the matching Transformers source revision or the Hub repository's own auto-mapped module. Use trusted model repositories since the worker executes their Python code. To reuse a snapshot, run `axonmill acquire` with the same weights, hub, revision and an empty output path, then pass that directory to `optimize --prepared`.

## Measurement and promotion

RSI sends identical token IDs to the base and candidate through a loopback adapter. Both execute in separate MuxRT workers on the same GPU and take turns. Quality uses teacher-forced prefill. At each position the base provides 127 token IDs. Each model normalizes against its full vocabulary and accumulates all remaining mass in a shared tail bucket. RSI computes forward KL in nats on these 128 buckets, averages positions within each sample, then weights each sample equally. This grouped KL can hide changes inside the tail. The report retains mean, P95, maximum and per-sample values at full precision.

The Blackwell profile accepts a mean KL at or below 0.005. Both prefill and decode must improve by at least 1% in geometric mean, with no measured shape slower. The search maximizes the weaker phase. An incumbent changes only for a further gain of at least 2%. The seeds cover torchao W8A16, two W4A16 layer selections and BF16 lowering combinations. Additional recipes keep the reference RMS reduction order, isolate compiled activation effects and measure W8A16 without grouped projections. Pruning is opt-in. The profile times batches 1 and 4. A round tests compatible single edits around the incumbent. Read `search_stop` to distinguish exhaustion of this neighborhood from a trial limit or build failure. The independent screening panel checks the proposed winner. The default CLI then evaluates the complete banks before publishing the release. Each independently confirmed recipe receives its own full throughput measurements. The controller ranks the throughput survivors by the smaller of the full-matrix prefill and decode geometric mean speedups, then runs full-bank KL in that order. It publishes the highest-ranked candidate that meets the quality budget. The release receipt records the ranking and each qualification decision. If every eligible alternative fails, the controller exports the baseline with `qualified: false`. Use `--screen-only` to explicitly request a provisional package.

The supplied reference uses the library's automatic attention selection. Set `reference_attention` to `eager` to reproduce the original pilot baseline. The throughput tests use untimed warmup and alternating paired waves. Prefill includes the first generated token. Decode measures subsequent generated tokens. Rates use worker execution times and exclude RPC latency. The search and confirmation panels use disjoint quality and speed records. The profile takes a fresh block of LongBench prompts starting at offset 32 and warms with four other examples. Use `panels_file` in settings to provide compatible panels with different lengths or batches.

## Fixed fidelity sample counts

The Blackwell profile pins the sample IDs in [fidelity-v1.json](../profiles/fidelity-v1.json). Each optimization run uses the same IDs for every recipe and renders them using the package tokenizer and chat template. The manifest under the workspace records the resulting token counts and fixture hashes. Prompt length varies with the tokenizer. Timing comparisons must use the same model and fixture hashes.

| Stage | Flat samples | Agent snapshots | Total | Qwen3.5-0.8B token positions |
| --- | ---: | ---: | ---: | ---: |
| Search, each candidate | 64 | 32 | 96 | 78,759 |
| Independent confirmation, promotion candidates | 320 | 192 | 512 | 498,433 |
| Final release qualification | Entire flat bank | Entire agent bank | 76,708 at the pinned RSI revision | 92,585,581 |

The search and confirmation budgets on the reference tokenizer are 80,000 and 500,000 positions. Both stages include all 16 flat sources and all three agent sources, with full and compact trajectories. The two stages use disjoint sample IDs and episodes. Each bank must independently meet the 0.005 mean KL ceiling. Each sample contributes equally within its bank. Both stages retain 127 teacher-selected tokens and one tail bucket per position. Prefill and decode use separate timing fixtures. Update the manifest version when changing sample membership.

## Extension points and evidence

- A transform takes a staging directory and stage parameters, writes packaged weights or operators and returns worker bindings. Use a registered plugin name or a `module:callable` in the recipe. Keep source inputs immutable and replace rewritten files atomically.
- A proposal plugin takes the incumbent recipe, evaluated recipe IDs and settings. It returns candidate recipes. An external agent can implement this interface while MuxRT, RSI and the acceptance policy stay under controller control.
- Working evidence includes `experiment.json` (inputs, hardware and panel hashes), `trials.json`, per-role MuxRT load receipts, raw RSI reports, paired timings, GPU telemetry and `result.json`. The final receipt contains SHA-256 hashes of the release files. The output includes the ABI manifest, worker and architecture source, tokenizer, checkpoint, recipe and selected operators.
- Run `python -m axonmill report /path/to/evaluation/report.json` for a compact throughput and fidelity table. Exact-zero KL fields are omitted from that view. A nonzero KL is displayed with significant digits. The quality gate uses the original value.
- To deploy, add the exported directory as a model path in a MuxRT deployment file. For this profile set `outside_pool_mib` to 1280. Set `MUXRT_MODEL_PYTHON` to the qualified worker executable and start MuxRT with the deployment. The package's `chat` task accepts role-tagged messages and applies its tokenizer's chat template.


## Full coverage and local capacity

Final quality qualification renders every record in the RSI flat bank and every recorded or derived agent view using the supplied tokenizer. The Qwen3.5 text adapter batches by length, tiles the vocabulary head and transfers the 127 teacher-selected IDs and log probabilities to the candidate through private shared memory. Both models execute inside MuxRT. The adapter computes all-position forward KL with the RSI tail bucket and records one row per sample. A complete release checks IDs and position counts against the rendered inputs. The included adapter has been tested with Qwen3.5. A different output head requires an equivalent adapter and protocol comparison.

The throughput sweep loads one model at a time with a dedicated 13,824 MiB fixed grant on the 16 GB pilot GPU. It uses all test and warmup rows of excerpt, long-4k, long-8k and mixed from RSI. It records the requested and observed batch sizes and phase times for each wave. Batches 1, 4, 8 and 16 are release cases; 32 and 64 probe device capacity. Each failure retains its dataset and batch. This capacity sweep uses benchmarking manifests with extended context and batch limits; the default serving package keeps the profile's original grant and batch limits. Tune the resource grants to the deployment GPU before testing other machines.

The first subset experiment is archived in [the pilot report](first-qualification.md). Its 0.05 threshold and eager-reference measurements apply only to that historical screen.

If both roles exhaust the fixed grant at the same batch, the capacity result remains visible. The speed ratio uses feasible, fully covered pairs, and each named dataset must have a complete pair. A candidate that fails a required shape that the base can run cannot pass. For a running job, `python -m axonmill status /experiments/qwen-08b/full-bank` reads the on-disk counts without sending inference work.

The bundled RSI throughput fixtures have 16 warmup prompts per file (eight per long-context width). For capacity probes above those counts the warmup wave is smaller than the requested batch. Inspect the saved per-wave timings for cold kernel dispatch before interpreting a single large-batch ratio as steady-state throughput.

The catalog CUDA profile uses `policy.screen_speed_first`. During search it
measures the configured batch and prompt shapes first. When the recorded speed
already fails a required threshold, the trial records its rates and
`quality_status=skipped_after_speed_rejection` and cannot be promoted.
Candidates that clear the speed gate run the complete configured quality panel.
Reference calibration and independent confirmation always include quality.
Disable the switch when collecting quality measurements for slow candidates.

## Screen native graph concurrency offline

MuxRT produces a matched replay with `replays/benchmarks/graph_batch.py` using one fixed worker, graph and weight file. The runner checks generated IDs, per-position diagnostic scores and request isolation before emitting a report. Use a trusted replay from the deployment GPU. AxonMill reads only the report.

```sh
python -m axonmill.compilers.select_batch replay.json --max-session-mib 16 > policy.json
```

The budget covers the sum of per-session reservations. Account for weights, resident runtime, transient work and other applications separately. The `graph-batch-v1` output includes the selected width, the screening budget, the total session reservation and the measured identities. Supply this trusted JSON file to MuxRT's offline verifier from the MuxRT source tree. The verifier prints the existing deployment path after checking the local budget and package. No optimizer installation is required there.

```sh
python -m builders.graph.batch policy.json target/release/muxrt \
    "$runs/pt2-1" "$runs/pt2-2" "$runs/pt2-4" "$runs/pt2-8" --max-session-mib 16
```

Each variant must run first at least once per workload. For each measured burst a candidate must beat serial in a majority of pairs and improve median elapsed time. Maximize the smallest median speedup across bursts, breaking ties toward less memory. Width one remains eligible. Rerun on traffic representative of the target deployment before promotion. This screen does not establish isolated request latency or equivalence to a third-party engine.

## Eliminate materialized channel joins

Use the unoptimized deployment as the input. For the combined plan, also supply a trace from that exact build as described in [the denoiser workflow](denoiser.md).

```sh
python -m axonmill.compilers.denoiser_plan base views.json --channel-views
"$HOST" import "$CHECKPOINT" candidate --graph "$EXPORTS/denoiser.onnx" --plan views.json
```

The pass indexes all readers by logical value and operand position. It marks a concat only when two distinct sources feed a nonempty set of compatible users. Every user must read the join as its main input to group normalization or a 1×1 projection. Any other use keeps the copy. Other operators and all logical edges stay unchanged. The native inspector checks shapes, operators, source bindings and the resulting physical plan independently.

Keep both deployments. A view extends both input lifetimes, so the sum of removed payloads need not equal the reservation change. Compare the actual session reservations, stepwise latents and RGB bytes. Use `axonmill.compilers.select_variant` on paired screening and independent holdout replays before deploying a candidate.

### Compare runtime builds without changing the offline plan

Run MuxRT graph_batch with --compare-workers at a fixed batch width twice.
Supply the baseline worker first in the first report and second in the
other. Keep the hardware, host, graph, weights, reservation and workload
order fixed. The two reports may come from different import formats when
the normalized artifacts and diagnostic outputs match.

```sh
python -m axonmill.compilers.compare_workers first.json reverse.json
```

This audit checks the binding summaries, reorders the measured pairs by
worker identity and reports the median time ratio and strict paired wins
per workload. Repeated improvement requires a ratio above one and more
than half of the paired wins in both orders on every burst. It does not
issue a deployment plan. Continue using select_batch for width selection
with one fixed worker.

### Audit a change across fixed and routed execution

Use MuxRT graph_peer with --executor in both orders. Every burst must exercise
all selected lengths and a fallback. Both workers must report actual mixed
projection launches and match the reference output. Pair these reports with
fixed graph_batch comparisons for the same workers, host, hardware, weights,
batch width and diagnostic fingerprint. Each pair fixes its own graph and
memory reservation.

```sh
python -m axonmill.compilers.compare_workers fixed.json fixed-reverse.json \
  --routed mixed.json mixed-reverse.json
```

The combined repeated_improvement flag requires both panels to pass independently.
Treat it as a regression check. External prefill and decode baselines still require
separate measurements.
