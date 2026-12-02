# Rotary and folded transfer pilot

The [MuxRT service results](muxrt.md) are the serving benchmark for this transfer. The isolated worker measurements below cover calibration and operator diagnostics.

Both recipes use the same family adapter. A prospective checkpoint can be checked on a CPU with only the AxonMill checkout and Python.

```sh
python -m axonmill family-plan /path/to/checkpoint
```

The [profile](../../../profiles/rotary-folded-transfer.json) accepts the dense Hugging Face wrapper `qwen3_5` with nested `qwen3_5_text`. The planner reads the layer schedule, hidden and intermediate widths, head counts, partial rotary width and GDN projection geometry from the checkpoint config. It checks BF16 tensor shapes in the safetensors headers before loading. Single-file and indexed sharded checkpoints are supported. Size names and directories play no role in eligibility. The allowlist covers the text path of this family. Other model types need their own compatible adapter. Execution requires the matching SM120 kernel environment.

## Reproduce on a compatible checkpoint

Use an empty work directory per target. The reference run supplies pinned family source and frozen input identifiers. The target supplies the original BF16 weights, tokenizer and native chat template. The native operator directory needs `libint8_decode.so` and `libmxfp8_matmul.so` for the local device.

```sh
python -m evidence.fivefold.transfer.panels "$MODEL" "$REFERENCE_RUN" "$DEVELOPMENT_PANELS" "$RSI_ROOT" "$WORK"
python -m evidence.fivefold.transfer.measure "$WORK" base "$NATIVE_LIBRARIES" "$WORK/bf16.json"
python -m evidence.fivefold.transfer.fit "$WORK" --dest "$FACTORS"
python -m evidence.fivefold.transfer.measure "$WORK" rotary "$NATIVE_LIBRARIES" "$WORK/rotary.json"
python -m evidence.fivefold.transfer.measure "$WORK" folded "$NATIVE_LIBRARIES" "$WORK/folded.json"
python -m evidence.fivefold.transfer.cached_quality "$WORK" "$NATIVE_LIBRARIES" "$WORK"
```

`FACTORS` is a new directory on a volume with room for the fitted projections. Omitting it uses temporary storage. The manifest binds the tensors to the checkpoint, calibration inputs and per-file checksums. Rebuild factors after changing checkpoints. All steps are deterministic commands and can run without an agent. During the local pilot, the reference was `prefill-rotary/run-fe04qtx9`, development panels were `disjoint-dev128` and the native libraries came from `346fe39b22481c05`.

## What transfers

- **Rotary** fuses Q/K normalization and rotary embedding on eligible prefixes. Both variants use calibrated rank-32 NVFP4 for a subset of paired MLP and GDN projections, FP8 for the remaining dense prefill paths, W4A8 for one- and four-row decode, per-GDN-block CUDA graphs, and a rank-128 vocabulary correction.
- **Folded** additionally incorporates the low-rank correction into the FP4 GEMM for supported row counts and refits vocabulary alignment. Each layer chooses the largest exact power-of-two rescaling supported by its E4M3 weight scales. Other row counts use the rotary projection path.
- Projection coverage scales with the decoder, evenly distributed across eligible layers for this pilot. The original checkpoint's layer rankings, fitted factors, vocabulary correction and captured graphs are model-specific. This transfer uses native grouped-head expansion and per-GDN-block decode graphs. The original 0.8B whole-stack graphs and its specially scheduled singleton prefill graph were not transferred.

## Measurement

The AxonMill package worker runs on an RTX 5060 Ti 16 GB. The BF16 reference uses the installed Transformers implementation with automatic attention and its Torch DeltaNet fallback. Each variant processes the same eight short and eight long LongBench inputs at batch 1 and 4, serially. After one warm-up wave, three passes generate nine greedy tokens per prompt. Throughput counts real input tokens and the eight cached decode steps. Measurements exclude model setup, graph warm-up and calibration.

Calibration uses 24 flat and 24 agent records. The disjoint evaluation uses 32 of each. Full-vocabulary prefill KL uses the dense scoring head and compares all rendered positions, including history and template tokens. Each record contributes equal weight. Cached decode KL and top-1 agreement compare the actual one-row output head on the final eight teacher-forced steps of each record at batch 1. Top-1 agreement measures fidelity to BF16. The release ceiling is a mean KL of 0.005 on each bank.

The [4B BF16 timings](../results/transfer-4b-bf16.json), [rotary results](../results/transfer-4b-rotary.json), [folded results](../results/transfer-4b-folded.json), [rotary cached scores](../results/transfer-4b-cached-rotary.json) and [folded cached scores](../results/transfer-4b-cached-folded.json) include the underlying measurements. The pilot applies the operators inside the package worker and does not publish a MuxRT release.

Both variants also executed on the native 0.8B checkpoint through the same transfer entry point. The planner checked 150 source projections on 0.8B and 200 on 4B. The two models fitted 33 and 44 projection pairs, respectively. On 0.8B one pair needed a scale multiplier of one, while the other 32 could preserve the original scales at sixteen. [Second-size verification](../results/transfer-family-0.8b.json)

## Isolated worker throughput

Aggregate input / cached output tokens per second, rounded to the nearest input token and one output decimal.

| LongBench input | Batch | BF16 | Rotary | Folded |
|---|---:|---:|---:|---:|
| short | 1 | 3,581 / 41.8 | 9,806 / 118.9 | 9,845 / 118.7 |
| short | 4 | 4,421 / 149.7 | 11,459 / 346.9 | 11,619 / 347.2 |
| long | 1 | 4,946 / 41.5 | 12,929 / 116.5 | 13,072 / 116.2 |
| long | 4 | 4,596 / 143.5 | 11,998 / 313.4 | 12,085 / 314.9 |

The speed panels span 288–308 and 1,023–1,024 input tokens. At batch one, both candidates delivered roughly 2.6–2.75× reference prefill throughput and 2.8× reference decode throughput. Both missed the project fidelity ceiling, particularly on agent histories.
