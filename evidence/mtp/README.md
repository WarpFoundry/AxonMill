# Qwen3.5 native MTP on RTX 5060 Ti

## Measured deployment profiles

A fresh confirmation on one RTX 5060 Ti produced **290.12 tok/s** for MuxRT
using the checkpoint's native MTP layer and a full-vocabulary INT8 draft
projection. SGLang 0.5.10 with native BF16 MTP produced **266.52 tok/s**.
The pooled speed gain was **8.86%**. The one-sided 95% lower bound on the
paired median speed ratio was **1.0873**. With a fully BF16 MTP head, MuxRT
produced **265.46 tok/s**, 0.40% below SGLang. Its median-ratio upper bound
was 0.9985. All three MTP arms exactly matched all 128 autoregressive outputs
on this GSM8K panel. The same autoregressive worker produced 73.39 tok/s.

We fixed these configurations before the confirmation. Both BF16 services
ran in four groups of four panel passes, alternating which service ran first
by group. Every service warmed all eight prompt shapes before timing.
The INT8 and AR services each ran 16 passes in a separately warmed process.
Each arm generated 8,192 measured tokens, using eight distinct prompts.
The raw traces, session order and paired reports are in the
[confirmation evidence](results/confirmation/protocol.json).

### Screening and transfer

The initial profile sweep and the subsequent transfer test used five passes.
On the transfer panel, which also exercises English questions, Python tasks
and two Chinese datasets, faster generation coexisted with differences in
the output tokens.

| Frozen panel and engine | Output tok/s | Exact vs MuxRT AR | Exact vs SGLang MTP |
| --- | ---: | ---: | ---: |
| GSM8K, MuxRT AR | 71.8 | 40/40 | 40/40 |
| GSM8K, SGLang MTP | 257.0 | 40/40 | 40/40 |
| GSM8K, MuxRT BF16, 32 ms slices | 255.6 | 40/40 | 40/40 |
| GSM8K, MuxRT BF16, affine RMS and 64 ms slices | 265.0 | 40/40 | 40/40 |
| GSM8K, MuxRT INT8 draft, 32 ms slices | 289.4 | 40/40 | 40/40 |
| Transfer, MuxRT AR | 73.1 | 40/40 | 20/40 |
| Transfer, SGLang MTP | 210.1 | 20/40 | 40/40 |
| Transfer, MuxRT BF16, 32 ms slices | 239.1 | 15/40 | 20/40 |
| Transfer, MuxRT BF16, affine RMS and 64 ms slices | 247.1 | 15/40 | 20/40 |
| Transfer, MuxRT INT8 draft, 32 ms slices | 275.0 | 20/40 | 20/40 |

Each row summarizes five passes over eight distinct prompts, with one warmup
prompt. Repeated generations of the same deterministic prompt share its
numerical behavior. The INT8 and BF16 MuxRT profiles with matched scheduling
agreed on 35/40 transfer outputs. One English question changed under the
draft-only optimization. Both MuxRT profiles exactly matched SGLang on both
code and both Chinese reading questions. The full-output criterion failed on
the transfer panel. The transfer speed ratio for the INT8 draft was 1.309
pooled, with a median lower bound of 1.110. Raw traces and first-difference
offsets are in [the transfer parity matrix](results/holdout-parity.json).

The BF16 affine profile's primary-panel pooled speed ratio was 1.031 and its
lower bound was 0.994 in the five-pass screening run. Its slice P95 was 59.6 ms.
The INT8 draft's corresponding slice P95 was 30.7 ms and request P95 was
244.8 ms. Slice budgets are soft. On the transfer panel the longest observed
INT8 slice lasted 42.8 ms when its configured budget was 32 ms. These measures
used one active request. Concurrent latency and large batches require separate measurements.

### Reproduce the profiles

Pass the six positional staging arguments shown by `python -m
evidence.mtp.muxrt --help` followed by these options. Each row uses the
unchanged dense BF16 target, all 248,320 output IDs and the full target
vocabulary head for verification. No layers or vocabulary rows are pruned.

```sh
--width 2 --graph-capacity 256 --capture-draft --resident-target \
--gdn-strategy snapshots --pack-mlp --pack-parallel --pad-tail \
--rounds-per-step 4 --slice-ms 32 --tokens 64 --repeats 5
```

For the BF16 affine profile, set `--norm affine --rounds-per-step 8
--slice-ms 64`. To reproduce the INT8 draft run, keep the 32 ms options
above and add `--draft-int8 /path/to/prepared-vocabulary`. Build that
directory using `evidence/mtp/prepare_draft_vocab.py` with the checkpoint,
its exact vocabulary tensor name, and the AxonMill `int8_decode` shared
library built for the deployed GPU. The package adds 245 MiB to the GPU
reservation. Source weights, target logits and the verification path retain
BF16. On GSM8K, the INT8 proposal layer committed 1,485 of 2,000 proposed
tokens versus 1,490 of 2,000 for the matched BF16 proposal layer.

The transfer panel takes the first two eligible records from each of MMLU-Pro,
MBPP, CMRC2018 and CrossWOZ in the frozen RSI sample file. The filter uses
rendered input length, source order and roles before the target message.
`holdout.py` reproduces `holdout-panel.jsonl` from RSI-evaluator commit
`1693e3870dc9e6935bcc46fca0e6420b9d0da0c3` and the local Qwen tokenizer.
We froze the IDs before the first transfer run. Full trials, accepted/proposed
counts, exact matches, per-pass ratios and scheduler slice durations are in
[the configuration comparison](results/comparison.json).

Width 1 and width 3 were also run through both resident engines. At width 1
MuxRT produced 236.5 tok/s and differed from AR on one prompt. At width 3 it
produced 259.4 tok/s and matched AR throughout, while SGLang at that width
differed from AR on one prompt. On the primary panel a fused RMS reduction
reached 278.1 tok/s and diverged from AR on one prompt. These variants are
included in the comparison with timings and output IDs. Reduced precision
and alternative reduction shapes can alter greedy decoding near a tie.
No downstream task-accuracy score was calculated from these comparisons.

## Reference setup and initial adapter

The SGLang reference uses the MTP layer included in the unchanged BF16
Qwen3.5-0.8B checkpoint. The comparison uses eight entries in source order from
[DeepSpec's GSM8K panel](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/eval_datasets/gsm8k.jsonl), the checkpoint
chat template with thinking disabled, a single request at a time, one warmup
and five measured passes of 64 greedy tokens per prompt. EOS is ignored to keep
the decode budget identical. The rendered IDs are in `gsm8k-panel.jsonl`.

The local SGLang 0.5.10 image contains upstream commit
`1519acf37c23f2189adb93f57ca9cd2db1bebf18`. Its `NEXTN` setting selects the
checkpoint's native MTP head through the EAGLE worker. The same target
directory supplies its 15 MTP tensors. Start the resident official server with
the following arguments, then send the fixed panel. For the autoregressive
reference, omit the four speculative arguments starting at `--speculative-algorithm`.

```sh
python -m sglang.launch_server --model-path /path/to/Qwen3.5-0.8B \
  --host 127.0.0.1 --port 8080 --context-length 2048 --max-running-requests 1 \
  --mem-fraction-static 0.7 --chunked-prefill-size 512 --cuda-graph-max-bs 1 \
  --attention-backend triton --disable-radix-cache --speculative-algorithm NEXTN \
  --speculative-num-steps 2 --speculative-eagle-topk 1 --speculative-num-draft-tokens 3
python sglang.py http://127.0.0.1:8080 gsm8k-panel.jsonl official.jsonl
```

`sglang-mtp-08.jsonl.gz` records the measured CPU wall time, including delivery
of output IDs. Input tokenization, server startup and graph capture precede the
measurements. These 40 waves emitted 2,560 tokens at 257.01 tok/s. SGLang
reported 1,540 accepted draft tokens, 2,070 proposed tokens and 1,035 verification
steps. Its raw acceptance counter also counts matches verified beyond the
final output boundary. The trace retains this counter and SGLang's own
acceptance-length statistic. For RSI, `accepted_tokens` counts the committed
draft prefix, and `verification_tokens` excludes the prefill token. See the
[upstream counter implementation](https://github.com/sgl-project/sglang/blob/1519acf37c23f2189adb93f57ca9cd2db1bebf18/python/sglang/srt/speculative/eagle_info.py).

The optional package entrypoint is `qwen35_mtp:bind`. It loads only the MTP
tensors from the package's own checkpoint and uses the target's existing
embeddings, vocabulary head and selected attention implementation. Each
request owns its target and draft caches. The cooperative worker proposes
`draft_tokens` tokens per round, verifies pending anchor and proposals in one
target forward and advances both caches to the accepted prefix. The initial
adapter supports single-sequence greedy generation. Other tasks and accepted
batch sizes use the package worker's existing path.

From the AxonMill checkout, `python -m evidence.mtp.muxrt --help` describes the
staging and measurement command. Supply an AxonMill text package, rendered
panel, a new measurement directory, the MuxRT executable, worker Python
interpreter and artifact cache. Width 0 selects autoregressive execution. The
runner creates a private package manifest and uses the MuxRT deployment and
startup probe before timing resident requests. Use the same file system for
the package and measurement directory to hard-link unchanged weights.

The first full comparison paired each MTP implementation against the same
MuxRT autoregressive reference. All 40 output sequences matched exactly.
At width 2 the eager MuxRT plugin measured 157.6 tok/s and MuxRT
autoregressive generation measured 71.8 tok/s. SGLang MTP measured 257.0
tok/s. SGLang's own autoregressive server measured 223.7 tok/s and generated
different greedy tokens for one of eight examples across all five repeats.
The compressed traces and `eager-comparison.json` retain both observations.

With a compact GDN verifier and a fixed target CUDA graph of capacity 256,
the same panel measured 183.8 tok/s. Four passes after the first measured
pass ranged from 82% to 86% of SGLang throughput. On fixture `gsm8k/7` the
first different token occurred at offset 15 on each repeat. The remaining
seven prompts matched. The graph is an opt-in package option.

Adding `--capture-draft` records the native MTP proposal chain for each
accepted prefix length. Shared draft KV is restored on request switches.
The compact and snapshot verifiers measured 230.6 and 225.8 tok/s,
respectively, on the full panel. The snapshot verifier reproduced every
output ID, while the compact verifier retained its earlier divergence.
The comparison files and compressed traces preserve all five repeats.

With `--resident-target --capture-draft --gdn-strategy snapshots` the active
hybrid cache stays in the graph. Scheduler switches and eager tails materialize
its committed state. This option measured 233.0 tok/s and reproduced all 40
reference sequences, a 3.2% increase over the snapshot graph with mirrored
caches.

For resident graph verification, an immutable package can select
`--gdn-strategy snapshots_direct_history` to write each convolution history
into its preallocated capture buffer. The prefix snapshots and commit rule
are the same as for `snapshots`. Ordinary eager verification allocates its
history locally. Choose the strategy per profile using full-request timing
at its intended generation length.
