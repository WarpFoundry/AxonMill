# Run a hardware qualification

AxonMill builds a MuxRT ABI 1 Python model package. The included worker supports token scoring, greedy cached generation and templated chat on CUDA. The Blackwell profile exercises the text path of Qwen3.5-0.8B. Each weight transform or operator declares its own supported model layouts. Other architectures may require another worker or transform and tokenizer-specific panels.

## Environment

Use a local MuxRT release with the Python worker and fixed CUDA grants, an RSI-evaluator checkout with its frozen quality and LongBench data, and an NVIDIA driver. The pilot used Linux x86-64, CUDA SM 120, PyTorch 2.8.0+cu128, Transformers 5.5.4, Triton 3.4.0, TVM 0.26.dev246 and the installed linear-attention kernels. Install safetensors, tokenizers, curl, a C++ compiler and a CUDA toolkit with driver headers and stubs. TVM and Triton may use separate Python environments. The exported fused package needs the compatible worker environment, CUDA driver and Triton for JIT operators. TVM itself is only needed when building its cubin. The weight-only seeds use torchao 0.13.0 during packing and in the MuxRT model worker. A BF16-only release can run without torchao.

Set the executable paths for the machine. Run from the AxonMill checkout.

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

The Blackwell profile accepts a mean KL at or below 0.005. Both prefill and decode must improve by at least 1% in geometric mean, with no measured shape slower. The search maximizes the weaker phase. An incumbent changes only for a further gain of at least 2%. The six seeds include torchao W8A16, two W4A16 layer selections and three BF16 lowering combinations. Pruning is opt-in. The profile times batches 1 and 4. A round tests compatible single edits around the incumbent. Read `search_stop` to distinguish exhaustion of this neighborhood from a trial limit or build failure. The independent panel decides which package gets exported. A failed confirmation exports the baseline with `qualified: false`.

The supplied reference uses the library's automatic attention selection. Set `reference_attention` to `eager` to reproduce the original pilot baseline. The throughput tests use untimed warmup and alternating paired waves. Prefill includes the first generated token. Decode measures subsequent generated tokens. Rates use worker execution times and exclude RPC latency. The search and confirmation panels use disjoint quality and speed records. The profile takes a fresh block of LongBench prompts starting at offset 32 and warms with four other examples. Use `panels_file` in settings to provide compatible panels with different lengths or batches.

## Extension points and evidence

- A transform takes a staging directory and stage parameters, writes packaged weights or operators and returns worker bindings. Use a registered plugin name or a `module:callable` in the recipe. Keep source inputs immutable and replace rewritten files atomically.
- A proposal plugin takes the incumbent recipe, evaluated recipe IDs and settings. It returns candidate recipes. An external agent can implement this interface while MuxRT, RSI and the acceptance policy stay under controller control.
- Working evidence includes `experiment.json` (inputs, hardware and panel hashes), `trials.json`, per-role MuxRT load receipts, raw RSI reports, paired timings, GPU telemetry and `result.json`. The final receipt contains SHA-256 hashes of the release files. The output includes the ABI manifest, worker and architecture source, tokenizer, checkpoint, recipe and selected operators.
- Run `python -m axonmill report /path/to/evaluation/report.json` for a compact throughput and fidelity table. Exact-zero KL fields are omitted from that view. A nonzero KL is displayed with significant digits. The quality gate uses the original value.
- To deploy, add the exported directory as a model path in a MuxRT deployment file. For this profile set `outside_pool_mib` to 1280. Set `MUXRT_MODEL_PYTHON` to the qualified worker executable and start MuxRT with the deployment. The package's `chat` task accepts role-tagged messages and applies its tokenizer's chat template.
