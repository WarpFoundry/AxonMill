# Export a denoising step

For the supported BF16 text workflow, start with [hybrid export](hybrid.md). The protocols below cover experimental strategies and have their own dependencies.

AxonMill isolates the stateless tensor computation of one diffusion step for offline inspection and rewriting. The engine supplies the noisy sample and the time embedding, owns the recurrence and schedules the next step. No engine sources or CUDA runtime are needed to export on CPU.

Use a trusted local Diffusers DDPM CIFAR-10 32 checkpoint with FP32 safetensors. The tested environment used PyTorch 2.14, Diffusers 0.37.0, ONNX 1.24 and safetensors.

```sh
python -m axonmill.compilers.export_denoiser "$CHECKPOINT" "$EXPORTS"
```

Both denoiser.pt2 and denoiser.onnx contain weights. Keep these files outside Git. Inputs are sample [1,3,32,32] and code [1,128] in FP32. Output is predicted noise with the sample shape. The adapter retains the original UNet forward, supplies precomputed positional codes and expresses the single-head attention projections as spatial 1×1 convolutions. The Torch capture uses only ATen operations, including scaled_dot_product_attention. Both spatial exporters reject custom call targets before saving. ONNX uses only standard opset 23 operators. GroupNormalization uses 32 groups and epsilon 1e-6. SiLU uses Sigmoid and Mul. The spatial attention block converts each NCHW tensor to a batch of one sequence with 256 features, runs one unmasked Attention head and restores the query shape. Re-export existing custom-domain files before using the new importer.

With seed 7 and timesteps 0, 123 and 999 the reloaded Torch export differed from the unmodified Diffusers model by at most 2.39e-6, 2.15e-6 and 1.20e-6 in absolute value. Each probe must pass torch.testing.assert_close with absolute and relative tolerances of 1e-4. The writer checks ONNX types and shapes. The optional independent CPU replay below also runs the exported file against the unmodified checkpoint. MuxRT's denoise_import replay checks both imports against the same checkpoint and native descriptor. Neither check establishes a speedup or a distributional image quality result.

For multiple independent providers see [offline strategy selection](strategies.md#denoising-graphs).

## Build an implementation plan for an installed engine

The installed host selects the native plugin from the trusted checkpoint.
Its graph builder normalizes a Torch or ONNX export and checks each weight.
Use Python 3.11 or newer and the matching MuxRT graph builder add-on.

```sh
"$HOST" import "$CHECKPOINT" base --graph "$EXPORTS/denoiser.onnx"
python3 -m axonmill.compilers.denoiser_plan base views.json --channel-views
"$HOST" import "$CHECKPOINT" candidate --graph "$EXPORTS/denoiser.pt2" --plan views.json
```

For the combined candidate, collect two matching steps from the base package
and choose a threshold in bytes. The inspection harness runs in MuxRT.

```sh
python3 "$MUXRT/replays/benchmarks/native_stock/denoise_installed.py" "$HOST" base --observations trace.json
python3 -m axonmill.compilers.denoiser_plan base combined.json \
    --channel-views --observations trace.json --minimum-bytes 4194304
"$HOST" import "$CHECKPOINT" combined --graph "$EXPORTS/denoiser.onnx" --plan combined.json
python3 "$MUXRT/replays/benchmarks/native_stock/denoise_installed.py" "$HOST" base candidate combined
```

The data-only planner validates the worker digest for traced convolutions,
then reuses the existing convolution and channel view passes. It rejects
already optimized input. Its output is a denoiser-implementations-v1 JSON
object containing the canonical graph and weight file digests and a list
of node numbers and implementations. The first two logical values are the
sample and timestep code. No plugin descriptor or executable is supplied
by the optimizer. The worker rechecks physical compatibility at import.
The threshold above is a test case. Measure runtime before deployment.

## Verify a staged deployment

Observations must match the plugin descriptor, worker and full safetensors
file. Recapture older reports without weights_sha256. Views alone can
still be planned without observations. To publish a checked directory,
supply all three import arguments. Use a fresh output path.

```sh
python3 -m axonmill.compilers.denoiser_plan base candidate \
  --channel-views --nearest-views --observations trace.json \
  --muxrt "$HOST" --checkpoint "$CHECKPOINT" --graph "$EXPORTS/denoiser.pt2"
python3 "$MUXRT/replays/benchmarks/native_stock/denoise_installed.py" "$HOST" candidate base --observations rewritten.json
python3 -m axonmill.compilers.denoiser_plan candidate packed \
  --scratch --observations rewritten.json \
  --muxrt "$HOST" --checkpoint "$CHECKPOINT" --graph "$EXPORTS/denoiser.onnx"
```

The installed host selects and inspects its plugin. Before renaming the
temporary directory, AxonMill checks the imported descriptor against the
proposed choices and slots, compares worker, model configuration, scheduler
and weight digests, and checks the denoising entry and latent update.
Scratch imports must also preserve the measured physical nodes. The root
denoiser-plan.json is an offline record. Run the installed replay again
to verify RGB separately.

MuxRT's verified DDPM replay covered six deployments across both formats.
The 67 selected implementations reduced reserved session memory from 31
to 6 MiB. Scratch placement retained the 6 MiB reservation.

## Remove single-use convolution columns

The native worker can gather tiles for a 3×3 projection directly from CHW input. AxonMill decides which projections should use this implementation. A phase trace records the logical result index on every physical operation and binds the source descriptor by SHA-256. Generate one candidate per threshold from the same unmodified trace. Only single-reader unfold outputs feeding the first operand of their own projection qualify.

```sh
python3 -m axonmill.compilers.denoiser_plan base conv.json --observations trace.json --minimum-bytes 0
"$HOST" import "$CHECKPOINT" conv --graph "$EXPORTS/denoiser.onnx" --plan conv.json
python3 -m axonmill.compilers.select_variant "$SCREEN"
python3 -m axonmill.compilers.select_variant "$SCREEN" --holdout "$HOLDOUT" --candidate conv/package/plugin.json
```

The first variant in each SDK measurement is the reference. The replay must already enforce identical RGB for every paired request. The ranking command returns the descriptor hash with the lowest median request time among candidates that win a majority of pairs and do not increase session reservations. It returns the reference hash if there is no improvement. Confirmation requires the same baseline, winner, checkpoint files, SDK, worker and hardware description with disjoint seeds (including warmups). Keep the exact measured worker with the selected descriptor. Requalify after recompilation or hardware changes. The selector assumes trusted reports. It does not test image quality against another engine.

On the RTX 5060 Ti, screening 0, 1, 4 and 8 MiB cutoffs selected all 52 projections. A separate 20-step comparison with 12 fresh seeds reduced median warm SDK latency from 424.05 to 325.18 ms. The measured configuration is specific to this checkpoint and machine.

## Independent ONNX validation

With both exports in the same directory, run these checks from AxonMill. Each checkpoint flag is optional if running only one model.

```sh
python -m unittest discover -s tests -p test_standard_onnx.py
OPENBLAS_NUM_THREADS=3 python -m axonmill.compilers.check_standard_onnx "$EXPORTS" --denoiser "$CHECKPOINT" --decoder "$DECODER"
```

ONNX Runtime 1.32 CPU gave a maximum absolute error of 6.20e-6 over the three denoiser probes. Its CPU provider lacked BF16 Gemm. The decoder check uses the ONNX 1.24 reference evaluator on a fixed vector of consecutive token IDs, starting at zero. For SmolLM2-135M-Instruct with capacity 32, positions 8, 23 and 26 disagreed with Transformers on the highest logit. The largest absolute logit error was 7.515625. Add `--require-reference-match` to fail on any decoder disagreement after printing the results. These observations do not measure the native engine.

## Selecting a denoiser batch width

Run the MuxRT denoise_batch replay with matched packages at a fixed admission limit. Supply the resulting report and a budget for **session reservations only**.

```sh
python -m axonmill.compilers.select_batch "$REPORT" --max-session-mib 36 > "$POLICY"
```

For task `diffuse`, the selector checks actual denoise grouping, at least two distinct step sequences and paired measurements with rotated order. Each candidate must win a majority of pairs in every workload. It maximizes the minimum median speedup and keeps width one below 1.03×. This conservative threshold is a tuning choice. Admission stays fixed, so four sessions of 9 MiB still cost 36 MiB when only two requests share a launch. The `denoiser-batch-v1` result identifies a measured deployment. MuxRT checks it locally with `builders.graph.batch` and owns live grouping, iteration state and error handling.

## Pack transient outputs after implementation selection

Use MuxRT's denoise_installed.py to record the first deployment with
`--observations trace.json`. Use its matching package as BASE. Collect a
fresh trace after any operator change. The optimizer checks the worker and
descriptor digests and reads the observed physical nodes and output sizes.

```sh
python -m axonmill.compilers.denoiser_plan "$BASE" scratch.json --scratch --observations trace.json
"$HOST" import "$CHECKPOINT" packed --graph "$EXPORTS/denoiser.onnx" --plan scratch.json
```

The denoiser-scratch-v1 plan preserves measured operator choices and binds
them to the original normalized graph and checkpoint. It assigns dense slot
numbers in first-use order. The search compares chronological packing with
three size-first orderings, charging each slot for its largest 256-byte
rounded output. An input stays live through its last reader's output
allocation. State writes, reusable results and the final result are excluded.
MuxRT rechecks lifetimes and derives byte capacities. Its default allocation
strategy remains available without a plan. Compare session reservations and
replay outputs before selecting a candidate. Packing is heuristic and may
increase reservations on another graph.

On the FP32 CIFAR-10 graph, MuxRT reported 31 to 20 MiB per session for 240
physical nodes and 9 to 8 MiB for 214 nodes with channel views and selected
implicit convolutions. Both exports reproduced all five baseline RGB results.
These numbers describe reservations only.

## Selecting a width with measured operator coverage

Use the MuxRT denoise_batch report from a single binary at multiple widths.
For each physical node the diagnostic records the largest number of requests
seen in a shared launch. operator_widths takes the minimum of those peaks
within each operator kind. Zero denotes individual execution.

```sh
python -m axonmill.compilers.select_batch "$REPORT" --max-session-mib 32 \
    --require-shared gemm conv3x3 group_norm attention unfold nearest
```

With --require-shared, each named kind must exist in the report. A candidate
above width one is eligible only if every node of those kinds reached the
candidate width. Serial execution remains available if the coverage or
latency criteria fail. Omit the option to evaluate a legacy report without
operator observations. Reports comparing different binaries at the same
width cannot be used to select a deployment.

On a single RTX 5060 Ti with four admitted DDPM sessions of 8 MiB each, the
joint convolution, channel view and scratch plan selected width four for the
tested bursts. The session budget excludes weights and resident overhead.

## Price the initial and recurrent steps separately

Run `python -m axonmill.compilers.phase_memory observations.json` on the
two-step trace from MuxRT's `denoise_plan.py --observations` or
`denoise_installed.py --observations`. Older single-step files keep their
original report. With `continuation_outputs`, the tool validates the ordered
samples and removes only explicitly observed state aliases from subsequent
transient lifetimes. A borrowed source must read one state with a unique
writer in that phase and match its shape and byte count. The engine checks
the actual storage layout and owns the state lifetime.

For the 240-node CIFAR-10 replay, n0 borrowed 12,288 bytes from the latent
written at n239. The modeled peak of live temporary payloads fell from
18,364,416 to 18,352,128 bytes. The initial step still needs its output
slot, so scratch packing uses the full initial graph. These numbers exclude
persistent state, allocator fragmentation and workspace reservations.
They cannot establish a change in device memory usage or throughput.
