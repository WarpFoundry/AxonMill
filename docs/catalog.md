# Reuse the strategy catalog

For the supported BF16 text workflow, start with [hybrid export](hybrid.md). The protocols below cover experimental strategies and have their own dependencies.

A model, a checkpoint revision, a device and an evaluation protocol identify an experiment. A strategy remains available after any experimental outcome. AxonMill never reads prior rejection decisions to suppress a future candidate.

## Run on a new model or GPU

The bundled execution profile targets NVIDIA CUDA and autoregressive Hugging Face models with a usable chat template, generation cache and causal logits. The model supplies its tokenizer and architecture. MuxRT and RSI execute every measurement. Install the [worker and compiler dependencies](workflow.md) and set `RSI_ROOT`, `MUXRT_BIN` and `WORKER_PYTHON`. Define `CUDA_HOME`, `AXONMILL_TRITON_PYTHON` and `AXONMILL_TVM_PYTHON` to enable the corresponding AOT candidates. Run the CLI with the worker Python environment. The example paths are placeholders.

```sh
python -m axonmill catalog
python -m axonmill run /models/checkpoint --hub organization/model \
  --device 0 --runs /experiments/axonmill
python -m axonmill history /experiments/axonmill
```

`run` pins the Hub revision, pairs the architecture source with the local safetensors, selects the GPU by UUID and creates a fresh run directory. Use `--revision` for an exact Hub commit, `--prepared` for an existing pinned source tree, and `--settings` for device grants and benchmark bounds. The default paired and dedicated grants scale with device capacity. Weights and runtime buffers for both workers must fit for paired timing. A changed GPU requires another measurement. CUDA results do not establish compatibility on an NPU, AMD GPU, or CPU.

The default sweep contains five standalone candidates before model/device filtering. The [review and admission decisions](strategy-review.md) explain their scope. Select an archived recipe by name with `--only`, or pass `--catalog profiles/replay-catalog.json` to replay the historical matrix. With the default catalog, `--include-pruning` adds the standalone pruning control. Repeat `--only NAME` to restrict an integration check. Use `--screen-only` to export a provisional comparison. The default path confirms all screen-eligible candidates, measures the full throughput matrix for each confirmed recipe, and ranks the throughput survivors using the full matrix. It scores the complete quality bank in that order until a recipe qualifies. A lower-ranked survivor can skip full-bank scoring once a faster recipe meets the same quality ceiling. The objective is the smaller of the prefill and decode geometric mean speedups, subject to the KL and per-shape gates. If every candidate fails, the run exports its baseline and records `qualified: false`.

## Add or inspect a scheme

The [catalog](../profiles/strategy-catalog.json) names atomic transforms and ordered compositions. Each transform specifies a registered plugin or a Python `module:callable`, its parameters, and any static capability constraints. `catalog --prepared /path/to/source --device 0` inspects checkpoint headers, architecture source and target capabilities without loading weights onto the GPU. Runtime binding and measured execution verify provisional matches. The executable `dense-decode-megakernel` strategy builds a package-local CUDA implementation for batch-one dense Qwen3 decode. The upstream SGLang NVIDIA implementation keeps its separate reference entry. See the [execution contract and reproduction command](kernel-strategies.md#whole-model-decode).

Use `--catalog path/to/catalog.json` to try additional strategies without editing the built-in library. Keep previous recipes when introducing a new implementation and assign a distinct recipe name or parameter version. The [pilot archive](../evidence/catalog-pilots.json) preserves original recipe IDs, target, baseline, policy and measured outcomes from earlier searches.

## Inspect a decision

Each run writes `strategy-results.json` next to its measurements. It contains the target UUID, driver, compute capability, checkpoint hashes, catalog and experiment digests, per-strategy status, available timings and KL metrics, confirmation results and rankings. Cases can be inapplicable, disabled by policy, outside the selected subset, missing a compiler, measured and rejected, or failed during execution. The run preserves each case and its reason. The release receipt and package hashes describe the artifact that actually shipped.

The repository ships the frozen throughput messages for 256 test and 32 warmup records together with their tool schemas and source metadata. The catalog runner renders them with the new model's own chat template. The fixed 96- and 512-sample quality fixtures also use the target tokenizer. A general causal scorer calls the model's public forward method, including architecture-specific output transforms. The existing Qwen3.5 adapter retains the verified tiled projection path. Models with different output contracts can supply a `score_worker` adapter. Long samples must fit the target model's actual context and the worker's memory grant.

To reuse recipes found by an external proposal plugin, run `python -m axonmill catalog-export /experiments/search --output extended-catalog.json` and pass `--catalog extended-catalog.json` on the next device. This copies the existing catalog and adds every previously unseen recipe from the run, including rejected and failed recipes. Execution outcomes stay in the original experiment. A custom transform's implementation and dependencies must also be available on the next machine.

After a screen-only run, `python -m axonmill release /experiments/axonmill/run-ID --output /releases/model` continues from its recorded evidence. Use a new output directory. It verifies the recorded CUDA target and evaluator/runtime identities. Full-bank rendering and scoring begin only for candidates that pass independent confirmation and the throughput gates.

The [cross-model replay evidence](../evidence/catalog-portability.json) records two model architectures on one RTX 5060 Ti. The same Triton recipe was timed again on the second checkpoint. The DeltaNet gate transform ran on the first architecture and recorded an unmet structural requirement on the second. The second run exported its baseline after screening, verified every package file against its receipt and served a chat request through MuxRT.

The [complete RTX 5060 Ti sweep](../evidence/catalog-sweep.json) covers all 46 executable recipes, including pruning. Seven packages initially failed to load because their weight selectors included an auxiliary head. AxonMill now selects quantization and pruning targets from the pinned architecture's parameter names on the meta device. All ten affected recipes were measured again through MuxRT. On this checkpoint, 23 recipes exceeded the fidelity ceiling and 23 missed a speed gate. The verified baseline package served the final chat request.

## Device measurements before catalog search

Each new CUDA catalog run writes `hardware-profile.json` before loading the baseline in MuxRT. An isolated worker on the selected GPU measures a device-memory copy (read plus write bytes) and a large BF16 GEMM. The report records free memory, SM count, L2 size, driver and worker versions. Resume uses the saved profile; the experiment pins its digest.

The probe reads an active BF16 MLP gate weight with the most common shape in the checkpoint. It derives row counts from the frozen prompts and configured batches, using padded lengths for prefill and one row per active sequence for decode. A warmed CUDA event interval includes activation conversion, matrix multiplication and output scaling. NVFP4 also records isolated activation packing time. BF16 arithmetic intensity and modeled copy/compute times provide context against the device references. Repeated projection calls can reuse L2. The copy and GEMM reference rates are achieved microbenchmark rates; they do not measure Tensor Core occupancy.

The planner estimates the speed ratio for each supported quantized implementation on this representative projection and orders trials by the weaker phase. Untimed strategies keep neutral priority. Equal scores retain catalog order. A profile with no matching projection still records device measurements. Every selected applicable strategy proceeds to the normal MuxRT tests, including candidates that look slow in the probe. The MuxRT throughput and KL gates govern the release decision. Nonlinear operators, cache traffic and speculative decoding need their own workload evidence.

Repeating `release` on the same published output verifies the manifest and all
declared package file hashes. For a qualified release or a completed search
with no eligible candidates, an unchanged experiment, search result and trial
ledger reuse the published decision without starting model workers. An incomplete
search remains eligible for retry. Older receipts take the normal qualification
path before gaining this reuse metadata. MuxRT can independently start the
published package with its local object cache and the package's runtime plugin.
