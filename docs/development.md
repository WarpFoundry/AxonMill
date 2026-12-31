# Development

## Current engineering goal · 2026-12-27

Support the [Qwen4 FP4-Local comparison on one 16 GiB RTX 5060 Ti](https://github.com/WarpFoundry/MuxRT/blob/main/docs/development-plan.md#当前研发目标2026-12-27).
AxonMill owns offline preparation and validation. MuxRT owns native execution,
scheduling and memory. Flare runs independently as the reference.

1. Validate the [pinned input](https://github.com/WarpFoundry/MuxRT/tree/main/replays/evidence/graph-checkpoint/qwen4-fp4-local) and record original tensor names, shapes, types, scale bindings and shard offsets. Preserve the mixed NVFP4 and MXFP8 export. No re-quantization, pruning, model substitution or edits to source files.
2. Describe attention, recurrent state, embedding lookups and expert routing in a versioned execution plan. Report unsupported graph operations explicitly. Keep the import and planning interfaces replaceable. Verify any layout change against the original tensor bytes and scales.
3. Provide device and host memory estimates and candidate residency plans for measured workloads. Confirm that the installed MuxRT worker can consume the plan without Python or a Flare runtime. Archive plan hashes and numerical checks alongside the input identity.

The joint gate requires real generation in both engines, matched runtime
settings, no lost correct answers, and MuxRT meeting or beating Flare on
prefill, first-token latency and decode at each input length. This remains
open. The BF16 release checks continue independently.

### Plan one mixed text worker

```sh
python3.12 -m axonmill.compilers.mixed_plan "$CHECKPOINT" "$PLAN" --device-mib 12288 --chunk 24
python3.12 -m unittest discover -s tests -p 'test_mixed_*.py'
```

The v1 planner runs the shard audit, emits 81 ordered operations across 40
layers, and records recurrent FP32 state, BF16 attention KV, top-8 routing
and a bounded cache of complete packed expert triples. Unsupported attention
operations and incompatible worker topologies fail before export. The plan
contains no weights. It pins configuration, index, nine weight shards and
two tokenizer assets. Use a fresh output file.

The mixed planner checks E4M3 codes and bound E8M0 block scales as it
hashes the original shards in 4 MiB chunks. It rejects either E4M3 NaN
(0x7f or 0xff) and the E8M0 NaN (0xff), reporting the tensor and relative
byte offset. These rules do not apply to packed E2M1 pairs in U8 storage.
This checks encoding validity only. Runtime activation rounding and
the service's selected arithmetic require separate verification.

On the pinned Qwen4 export this covered 32,047 E4M3 tensors (5,436,294,912
bytes) and 375 E8M0 scale tensors (64,813,056 bytes). The
[512-row plan](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/qwen4-fp4-local/placement-trials/broad-plan.json)
was byte-identical after adding the check. Run the regression suite with
`python3.12 -B -m unittest discover -s tests -p 'test_mixed_*.py'`.

For this worker, 3,536 MiB covers the resident arena, scratch, CUDA allowance,
work and one session. Each expert slot adds 1,769,472 bytes. The planner fits
whole slots into the remaining budget and caps the result at the checkpoint's
expert count. Host memory reserves 768 MiB for worker metadata and staging.
These are admission estimates. File-backed OS caches and other processes
consume additional resources. The planner does not measure or predict speed.

To retain replaceable experts on the host, add `--host-mib 11264` to the
example command. This opts into a two-tier worker. Omitting it keeps the
original file-backed policy. The planner assigns the smallest uniform
number of fixed experts per layer that lets all other packed triples fit
in host RAM. At least one top-k row must still fit in replaceable device
slots. An insufficient explicit budget fails before the checkpoint scan.

For the pinned input the new plan has SHA-256
`08258278b683446f9fa5848271f762363c30115341eccaf29536607fbcf16207`.
It grants 12,288 MiB on device and 11,231 MiB on host. Each of 40 layers
reserves expert IDs 0 through 100. The remaining 6,200 experts are backed
on demand in RAM and share 1,146 replaceable device slots. No input prompts,
benchmark traces or routing frequencies enter the placement decision.
These counts describe capacity. They do not establish performance parity.

### Fit a prefill grant to both memory budgets

Use `--fit-prompt TOKENS` instead of `--chunk` to minimize the number
of prefill grants for one target length (1–2,048). The planner considers
multiples of the worker's eight-row tile through 512 rows, choosing the
smallest width on a tie to preserve expert capacity. It uses only the
target length and allocation constraints. The same plan serves every
request and contains no prompt IDs. Without either flag the default
remains 32 rows.

```sh
python3.12 -m axonmill.compilers.mixed_plan "$CHECKPOINT" "$PLAN" \
  --device-mib 14848 --host-mib 7316 --placement min-host \
  --fit-prompt 512 --kv-dtype float8_e4m3fn --moe-prefill nvfp4
```

The 512-row workspace requires 7,383 MiB of host backing including the
worker reserve. Under the tighter 7,316 MiB cap, two 256-row grants fit
while preserving a full decode pass. The fitted plan still uses the v1
allocation fields. Measure latency and throughput in the installed
worker before choosing between feasible plans.

The [installed MuxRT trials](https://github.com/WarpFoundry/MuxRT/tree/6b79f791/replays/evidence/graph-checkpoint/qwen4-fp4-local/projection-groups)
used the same worker executable for three allocations. This fitted plan
(SHA-256 `235255b88ae32eda911d2784e3e1f069bbbb1d2e639cb91c4089cc9628fc67e0`)
provided 6,690 slots, including 330 replaceable slots. The median time
to first token for 512 inputs was 3,132 ms. The 512-row plan with a larger
host allowance reached 2,699 ms. Only the latter ran the new full accuracy
panels. Both plans matched the earlier worker's generated IDs and scores
on the service probes. The matched Flare gate remains open.

### Fixed expert order

For a host-backed plan with a positive fixed quota, add
`--fixed-order first-route` to let each layer retain the first distinct
experts selected in token order, with router rank breaking ties within
a token. The plan carries only the policy name under `routing.fixed_order`.
MuxRT owns the resulting assignment until the worker exits. A long-lived
worker may see different demand from its first requests. Compare fresh
processes with identical request order and record the warmups.

The default `--fixed-order id` preserves the original plan bytes. Both
modes use the same allocation and leave router scores, token order,
activations and checkpoint bytes intact. An older worker that validates
routing strictly will reject the optional field.

The [MuxRT replay on RTX 5060 Ti](https://github.com/WarpFoundry/MuxRT/tree/285bf2995ea0018f9a3f10690ed2bffd05b0bd60/replays/evidence/graph-checkpoint/qwen4-fp4-local/first-route)
used one binary and two plans differing only in this field. To reproduce
the first-route plan in AxonMill, use

```sh
python3.12 -m axonmill.compilers.mixed_plan "$CHECKPOINT" "$PLAN" \
  --device-mib 14848 --host-mib 7383 --placement min-host --fit-prompt 512 \
  --kv-dtype float8_e4m3fn --moe-prefill nvfp4 --fixed-order first-route
```

Both run orders improved 128- and 512-token first-token latency in this
workload. At 16 tokens the repeat regressed. The 512-token trace included
470 expert uploads during prefill, up from 398. The response files for
both frozen panels matched the prior worker. The longer panels reached
6,267 MiB of sampled process-tree RSS. Keep the full host reservation.
The signed Flare comparison remains diagnostic.

### Comparing routed activation policies

For a W4A16 control, replace `--moe-prefill nvfp4` above with
`--moe-prefill bf16`. In v1 the BF16 policy omits
`routing.prefill_activation`. The [installed MuxRT comparison](https://github.com/WarpFoundry/MuxRT/tree/047eaf5246dcc13b7a74cc1cbb29f647f586a59d/replays/evidence/graph-checkpoint/qwen4-fp4-local/routed-batches)
verified that the plans differ only in this field. The checkpoint hashes,
KV representation, 512-row grant and placement stay fixed. Both plans
scored 493/768 on the frozen questions, but each answered 35 questions
correctly that the other missed. Keep separate answer records for each
policy. The W4A16 plan SHA-256 is
`a7661f88020e8bc8c26e98b33768dd4c4551fbfade7626d90747dab3872b9aad`.

### Bounding host backing

Host-backed plans default to `--placement max-lru`. On a machine with
limited available RAM, use `--placement min-host` to maximize the uniform
device-only quota while leaving enough replaceable slots for one full
decode pass (layers × top-k). Both choices use the same v1 allocation
fields. Routing, activations and weight identities are unchanged.
The host budget remains an upper bound. When the device already holds
the whole model, host backing is unnecessary. Otherwise an insufficient
host cap or decode reserve is rejected before scanning weights.

With `min-host`, `--reserve-experts N` overrides the replaceable GPU slot
minimum. Use at least top-k slots. The actual reserve can be larger because
each layer receives the same whole number of fixed slots. For example,
with 14,848 MiB of device memory and a 512-token grant, a minimum of 64
leaves 77 replaceable slots and fixes 165 experts per layer. This reduces
the planned host grant from 7,383 to 6,911 MiB. It gives up the guarantee
that the cache can retain an entire decode pass. Check transfer counts
and service timings on the target workload before choosing a reserve.

`--preload-experts` requires `--fixed-order first-route`. It emits
`routing.preload_experts=true` so the worker reads packed expert weights
at startup. The first distinct routes still determine the fixed GPU set.
The slot budgets stay unchanged, but startup and initial host memory use
can increase. Omit this flag for on-demand loading and older workers.

`--cache-inputs` reserves CPU memory for the token embedding, packed
n-gram rows and block scales. The compiler totals their original bytes
from the audited checkpoint, rounds up to MiB and subtracts this from
`--host-mib` before fitting experts and prefill chunks. The exported
`allocation.host_mib` includes the reservation. The worker checks
`allocation.input_cache_bytes` against the shard headers at import.

For the local Qwen4 FP4 checkpoint, keeping the 512-token chunk and
3,920 host expert slots with the 14,848 MiB device plan requires
19,340 MiB of host budget with this flag, up from 7,383 MiB. Allow
additional memory for the OS and other processes. Omit the flag on
smaller systems or with older workers.

`--pin-experts N` lets a worker page-lock up to N existing host slots for
direct GPU transfers. The optional `allocation.pinned_expert_slots` field
is omitted at zero. The count cannot exceed `host_expert_slots`. It does
not increase the host grant or alter placement, weight bytes or activation
precision. For the 7,383 MiB grant, 606 slots occupy 1,022.625 MiB.
The worker can fall back to pageable storage under memory pressure.
Measure throughput and host memory pressure together before enabling it.

With the same 12,288 MiB device and 11,264 MiB host budgets, the compact
plan assigns 121 fixed experts per layer and 346 replaceable slots. Its
host grant is 9,881 MiB, down from 11,231 MiB. A smaller replaceable cache
can cause more transfers between layers or requests. Compare full service
times and memory for both plans on the target hardware.

[Installed MuxRT measurements](https://github.com/WarpFoundry/MuxRT/tree/b39657ca/replays/evidence/graph-checkpoint/qwen4-fp4-local/compact-residency)
on one RTX 5060 Ti used a larger device budget to reduce host pressure.
Reproduce that exact candidate with

```sh
python3.12 -m axonmill.compilers.mixed_plan "$CHECKPOINT" "$PLAN" \
    --device-mib 14848 --host-mib 11264 --chunk 24 --placement min-host \
    --kv-dtype float8_e4m3fn --moe-prefill nvfp4
```

Plan SHA-256 is `0bfd471cec30d6f1e6d22fe31a26ba799a23c2358bb964cea9aa2447aee07a15`.
Its host grant is 7,316 MiB. The installed worker used 14,274 MiB peak
sampled VRAM, up 2,560 MiB from the earlier run. The 512-token median
first-token latency fell from 6.20 to 4.53 seconds and decode increased
from 32.42 to 40.81 tokens/s. These runs changed both the device budget
and placement, and host load varied. All 768 answers matched the previous
MuxRT A4 run. The matched Flare gate remains open.

### Selecting runtime KV storage

The original model keeps all packed weights, global scales and block scales.
By default the session uses BF16 K/V. For the signed FP4-Local comparison,
add `--kv-dtype float8_e4m3fn` to the host-backed example above. The resulting
plan has SHA-256
`88437aa29a39398e0e521fc003ed5610ed7a11c069407dcff13e0e6a9057d059`.
Only `state.full_attention` and the explicit unit `state.kv_scale` change.
The linear recurrent matrix remains FP32. This policy requires an explicit
null checkpoint KV quantization setting and no K/V projection scale tensors.
A checkpoint with its own scales requires separate handling.

The [signed buffer inspection](https://github.com/WarpFoundry/MuxRT/blob/main/replays/evidence/graph-checkpoint/qwen4-fp4-local/deployment.json)
identifies the main K/V storage type. It does not verify activation arithmetic,
accuracy or the actual sequence of graph executions.

On the pinned checkpoint, 6,992 MiB reproduces the default 2,048 slots.
The first example with default BF16 cache and file backing yields 5,186 slots and plan SHA-256
`9b03e5c4c5c10451cb86386b98d98fd947f9ae750e4e9dd280682f747cb6e144`.
Pass that file as the optional second argument to MuxRT's
[plugin build script](https://github.com/WarpFoundry/MuxRT/blob/main/extensions/mixed-moe/build.sh).
The runtime reads JSON and needs no offline tool installation.

### Inspect original mixed weights

Run the offline inspector with a new output path. It needs only the Python
standard library. The output contains no model payloads.

```bash
python3.12 -m axonmill.compilers.mixed_layout "$CHECKPOINT" "$LAYOUT"
python3.12 -m unittest tests.test_mixed_layout
```

The v1 layout records the absolute byte offset within each original shard,
stored shape, dtype and size for every tensor. Each packed matrix names
its block scales and, where applicable, its input and global scales.
The inspector validates dense scale groups, expert triples and PLE table
shards. The exported MTP configuration lists the same rule under local
layer 0 and absolute layer 40. The plan exposes the unused absolute rule
when both definitions agree. Other unmatched rules fail validation.

For the [pinned Qwen4 source](https://github.com/WarpFoundry/MuxRT/tree/main/replays/evidence/graph-checkpoint/qwen4-fp4-local),
the inventory covered 127,184 tensors. The generated layout SHA-256 was
`fb5fd7102dbd3c1f089324da81520e4a107db4c0fa37689a12633feb3feb41fb`.

| Access group | Source bytes | Intended use |
|---|---:|---|
| resident | 3,781,724,700 | Dense text parameters and shared metadata |
| routed | 18,119,639,040 | Select experts per layer |
| lookup | 11,520,258,048 | Fetch PLE rows on demand |
| auxiliary | 884,948,928 | Preserve visual and draft tensors |

These totals exclude workspace, runtime state and allocator overhead.
The inventory does not certify graph coverage or a runtime memory fit.

**First contribution idea** · Try both graph frontends on a supported checkpoint. Include the model revision, AxonMill commit, dependency versions and the first failing operation. A small synthetic reproducer is more useful than a full model upload.

Use Python 3.12 in the source root. The gpu-tests extra adds TorchAO for CUDA tests.

```sh
python -m pip install '.[graph,gpu-tests]'
python -m unittest discover -s tests -t .
python -m unittest discover -s builders/graph -t .
```

Record which GPU checks were skipped. For a portable planner change, also exercise the
installed wheel from outside the checkout in a fresh Python 3.12 environment.

```sh
python -m pip install build
python -m build
envdir=$(mktemp -d)
python -m venv "$envdir"
"$envdir"/bin/pip install --no-deps dist/axonmill-0.1.0-py3-none-any.whl
(cd "$envdir" && bin/axonmill --version)
```

Use a clean checkout and an unused environment path. The build creates the
wheel from the source distribution. Verify the packaged profiles and license
when changing packaging.

## Contributing

For a new strategy,
describe the graph contract, target hardware and fallback when the strategy
does not apply. Include a small test that works without downloading weights.

When reporting a performance change, include the baseline revision, device,
precision, workload and command. Report rejected candidates and correctness
failures alongside timing results. Keep weights, build caches and local paths
out of patches. See [third-party notices](../THIRD-PARTY-NOTICES.md).

### Selecting routed expert activations

Add `--moe-prefill nvfp4` to the E4M3 KV example for an experimental
single-term NVFP4 activation plan. The original FP4-Local checkpoint,
12,288 MiB device budget, 11,264 MiB host budget and 24-token chunk yield
SHA-256 `7563f4e8fc82b9bb4c1040117e596704e97011a5a0b1bd19cede32f99890b95e`.
Only `routing.prefill_activation` changes. The planner checks the input
scale binding for each gate, up and down projection of each routed expert
in the first 39 layers. MuxRT reads the scale values at runtime. The last
layer and decode keep BF16 expert inputs. Shared experts are unchanged.
Omitting the flag retains the original plan. This policy encodes a candidate
precision schedule pending a comparison of actual graph launches.

### Larger prefill workspaces

The optional mixed worker accepts `--chunk` from 1 through 512. The
default stays at 32. For every row beyond the original 32, the planner
budgets 94,224 additional bytes for BF16 residuals and inputs, FP32 gains
and updates, and top-eight routed outputs. It rounds the total increase
up to MiB and reduces the number of device expert slots before fitting the
host tier. This bounds the workspace independently of the selected experts.

Changing only the previous command's chunk to 512 yields SHA-256
`00a39753097d8bdf39cb2d8ec561bc91a1a67446d946b7677eb80e968986fac4`.
The 12,288 MiB budget now fits 5,160 GPU slots. Larger grants can reuse
experts across more tokens but increase work between cancellation checks.
Choose a size using end-to-end measurements on the target machine.

### Compare residuals along a mixed text plan

Use the optional NumPy dependency from the graph extra. Run the comparison offline.
The native runtime only writes the trace in an instrumented checkout.

```sh
python3.12 -m axonmill.compilers.residual_drift plan.json request control.trace shared.trace > drift.json
python3.12 -m unittest discover -s tests -p test_residual_drift.py
```

Each request line specifies `input_ids`, `max_new_tokens` and a `continuation` with
one fewer token than the output count. Both runs consume these same IDs even
when their own winners differ. Each trace starts with a JSON line containing
`format` (`axonmill.residuals.v1`), the complete `plan` and the residual `width`.
An optional nonempty string `observer` identifies a trace producer. The report
records both names when present. For external traces the plan defines the
comparison coordinates, without asserting the same runtime placement. The
plan, width, operation order and token histories must still match.
Each step starts with a JSON line containing `position` and `ids`. In plan order,
write the operation pair as a JSON line followed immediately by the last row
of its output residual as exactly `width` little-endian BF16 words. Each prompt
must fit one grant. Decode advances by one token.

The report lists the first changed graph index per step, then bit differences,
root mean square error and relative L2 error per operation and phase. Relative
L2 is undefined for zero control energy. This measures accumulated divergence.
A large difference after a layer can originate in earlier layers. Use the
separate answer retention check to decide whether a change helps.
