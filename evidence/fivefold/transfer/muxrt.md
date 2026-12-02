# Qwen3.5-4B on MuxRT

Three serial runs admitted the original BF16 package, the rotary recipe and the folded recipe to independent MuxRT services. The Rust SDK submitted every measured request over a Unix socket. Each CUDA worker reported a private async pool backed inside a fixed 14,592 MiB grant. This pilot covers one resident model and one active request at a time. Batch four means four sequences in that request.

## End-to-end generation

These are generated tokens per second measured from the SDK call through its complete reply, including prefill, eight cached steps, scheduling and IPC. Each case used eight frozen LongBench prompts, nine greedy tokens per prompt and three measured passes after a warm-up batch. All packages used the same target template and inputs. Startup is recorded separately.

| Input tokens | Batch | BF16 | Rotary | Folded |
|---|---:|---:|---:|---:|
| 288–308 | 1 | 31.81 | 57.46 | 58.24 |
| 288–308 | 4 | 74.38 | 149.00 | 149.70 |
| 1,023–1,024 | 1 | 21.99 | 43.00 | 44.19 |
| 1,023–1,024 | 4 | 32.29 | 74.28 | 75.58 |

At long input, batch one, worker prefill/decode throughput inside these same requests was 4,930/41.3 for BF16, 12,881/65.4 for rotary and 13,024/68.7 for folded. The previously reported 116–119 cached tokens/s came from a different allocator and graph scope in the isolated worker.

## Findings during service admission

- The original recipe exhausted the private pool while converting a fully GPU-resident BF16 model. The transferred package now loads on the host, converts one decoder block at a time, and places the remaining tensors on the GPU before inference.
- The dynamically allocating whole-GDN-block graph failed during fixed-pool warm-up. In the async pool, each GDN layer captures its paired input, decay and beta projections with preallocated outputs. The original recurrence runs on the GPU. Its execution accounts for part of the gap between the two benchmark paths.
- Long batch-four prefill exhausted the private pool with an unbounded expanded MLP tensor. The transferred package now processes up to 1,024 independent MLP rows at a time.
- Full-sequence vocabulary logits also exhausted the folded worker's pool on a suffix-only scoring request. Exported text packages compute the requested suffix while retaining a dense tile for the vocabulary head.

The service quality probe scored 16 positions from each of eight held-out ordinary inputs and eight agent inputs. The candidate used BF16's top 128 tokens plus one shared probability bucket for the remaining vocabulary. Mean KL on ordinary/agent samples was 0.02396/0.03280 for rotary and 0.02500/0.02933 for folded. These limited-position, bucketed values cannot replace release qualification with full-vocabulary distributions.

## Engine-only comparison

An additional A/B test held the BF16 package, SDK workload, worker and GPU grant constant and buffered JSON frames on the client and server. For the first four-sequence, 1,024-token batch, client write syscalls went from 8,281 to 3. Generation request time summed across each case fell by 0.25–0.81% in this run. Greedy token sequences and the BF16 scoring replies matched. The service still flushes admission before waiting for completion. The dedicated Rust socket, scheduler and SDK worker-failure tests passed. The standalone Python step-budget fixture could not select its CPU-only package using this checkout's default GPU placement. An explicit CPU selection passed the initial cases but timed out waiting for the fixture gate.

The measurements include per-request token IDs, SDK wall time, worker phase times, binary hashes, fixed-pool receipts and score samples. [Raw evidence](../results/transfer-4b-muxrt.json) · [MuxRT PR 14](https://172.17.17.64/wcx/MuxRT/pulls/14)

## Repeat the service run

Prepare inputs, factors and the two fitted alignment files using the [transfer calibration workflow](README.md). Run the suite in the AxonMill checkout with a new output directory and a cache that can hold the checkpoint, calibrated factors and release metadata.

```sh
python -m evidence.fivefold.transfer.suite "$WORK" "$NATIVE_LIBRARIES" "$OUTPUT" \
  --muxrt "$MUXRT_BIN" --worker "$WORKER_PYTHON" --cache "$MUXRT_CACHE" \
  --peak 14592 --outside 1536 --driver "$SDK_DRIVER"
```

Build [sdk_driver.rs](sdk_driver.rs) as a Rust 2021 binary with dependencies on the tested MuxRT crate (a local path dependency) and serde_json 1. The client uses Linux process I/O counters. Omitting the driver uses a Python Unix-socket client against the same running MuxRT service. An out-of-tree MuxRT binary can use `MUXRT_CATALOG_TOOL` pointing to that checkout's `tools/catalog.py`. The suite stages local sources, lets the engine verify and materialize each release and shuts down one instance before starting the next. The package grant and measured workload apply to this hardware and pilot.
