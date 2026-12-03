# Native MTP on Qwen3.5-4B

This experiment compares the checkpoint's native one-layer MTP head on a
16 GiB RTX 5060 Ti. A resident SGLang 0.5.10 server and the MuxRT package
read the same two BF16 checkpoint shards. The supplementary INT8 package
represents the draft vocabulary matrix with one scale per row. All 248,320
draft rows and the full BF16 target vocabulary remain present.

## Eight-prompt pilot

Each service warmed all eight prompts before its eight measured passes. The
measurement covers the resident client request through delivery of the last
token, with one request in flight, greedy generation and exactly 64 output
tokens. The two MuxRT speculative profiles use two proposals per verification
round and the snapshot GDN verifier. SGLang uses the same proposal width.

| Engine and mode | Output tok/s | Exact vs SGLang MTP | Exact vs SGLang AR | Exact vs MuxRT AR |
| --- | ---: | ---: | ---: | ---: |
| SGLang AR | 44.93 | 40/64 | 64/64 | 40/64 |
| SGLang native MTP | 72.22 | 64/64 | 40/64 | 48/64 |
| MuxRT AR | 39.92 | 48/64 | 40/64 | 64/64 |
| MuxRT BF16 MTP | 75.34 | 56/64 | 40/64 | 56/64 |
| MuxRT MTP, INT8 draft vocabulary | 79.88 | 56/64 | 48/64 | 48/64 |

MuxRT measured 4.3% faster with the BF16 drafter and 10.6% faster with
the INT8 draft projection than native SGLang MTP. The one-sided 95% lower
bounds on the paired median speed ratios were 1.040 and 1.103. Both
profiles diverged from the SGLang MTP transcript on one of eight distinct
prompts, repeated eight times. On that Chinese dialogue prompt, SGLang's
own MTP and AR departed at token 17. MuxRT with the INT8 draft matched the
SGLang AR transcript throughout that prompt. All Python and Chinese reading
prompts matched across all five roles. Repeated deterministic trials measure
timing variation. They add no new input coverage.

The package forward uses fixed target and draft graphs of capacity 256,
keeps the active request's attention and recurrent states resident, and
pads the final verification block. The BF16 arm uses packed projections,
a framework RMS reduction with a fused affine operation, up to eight rounds
and a 64 ms soft scheduling budget. The INT8 arm uses packed projections,
stock RMS operations, up to four rounds and a 32 ms soft budget. The
unaltered AR profiles serve as independent engine-specific references.
No layers were removed. See the [pairwise traces](pilot/pairwise.json) and
the [BF16](pilot/bf16-report.json) and [INT8](pilot/int8-report.json) paired
reports for every comparison.

A two-pass control kept the INT8 arm and its scheduling parameters, disabling
packed input and MLP projections. It measured 77.28 tok/s and matched
10 of 16 SGLang MTP outputs. The packed arm matched 14 of the corresponding
16 outputs. The ordinary BF16 graph without packing or affine RMS reached
70.23 tok/s in that control. See [the control measurements](pilot/packing-control.json).

## Reproduction

Use the [parent runner](../muxrt.py) with the checkpoint's stock AxonMill
MuxRT package. The BF16 and INT8 benchmark commands respectively take these options.

```sh
--width 2 --graph-capacity 256 --resident-target --capture-draft \
--gdn-strategy snapshots --pack-mlp --pack-parallel --pad-tail \
--rounds-per-step 8 --slice-ms 64 --norm affine --tokens 64 --warm-panel
```

```sh
--width 2 --graph-capacity 256 --resident-target --capture-draft \
--gdn-strategy snapshots --pack-mlp --pack-parallel --pad-tail \
--rounds-per-step 4 --slice-ms 32 --draft-int8 PATH --tokens 64 --warm-panel
```

The draft preparation command uses the indexed checkpoint tensor
`model.language_model.embed_tokens.weight`. The private package staging
directory contains the INT8 codes, scales and local compiled SM120 kernel.
The BF16 source shards have SHA-256 digests
`26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61` and
`cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188`.

Follow the [SGLang launch arguments](../README.md) with the Qwen3.5-4B
checkpoint and `--mem-fraction-static 0.81`. Use `--warm-panel` in both
clients. The 4B tokenizer produced exactly the existing [pilot input token
IDs](../holdout-panel.jsonl) from the frozen messages. The independently
frozen [confirmation messages](confirmation-messages.jsonl) select the next
four eligible items per source. Their [4B rendered IDs](confirmation-panel.jsonl)
exclude target answers.
